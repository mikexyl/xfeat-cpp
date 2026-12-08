// CaseVPR sequence-to-frame matching with the TensorRT encoder and the C++ back-end.
//
// The C++ counterpart of python/eval_casevpr_seq2frame.py: the same frame selection,
// the same inter (reference traversal -> query traversal) and intra (online,
// time-excluded) databases, and the same detections CSV, which
// jist_mixvpr_recall_example --external-detections-csv scores. The Python driver
// runs this executable when given --implementation tensorrt.

#include <algorithm>
#include <boost/program_options.hpp>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <opencv2/imgcodecs.hpp>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "xfeat-cpp/place_recognition/casevpr_backend.h"
#include "xfeat-cpp/place_recognition/casevpr_trt.h"

namespace fs = std::filesystem;
namespace po = boost::program_options;

namespace {

struct Pose {
  double timestamp = 0.0;
};

struct Frame {
  fs::path image;
  double timestamp = 0.0;
};

struct DatasetDescriptors {
  std::vector<cv::Mat> frame;     // 1 x D per frame
  std::vector<cv::Mat> sequence;  // 1 x D per frame, empty for the first seq_length - 1 frames
};

struct Detection {
  std::string database;
  std::string first_dataset;
  std::string second_dataset;
  fs::path first_image;
  fs::path second_image;
  float tf_value = 0.0f;
  double score = 0.0;
};

double secondsSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// ---------------------------------------------------------------------------
// Frame selection, identical to python/eval_casevpr_seq2frame.py select_frames().
// ---------------------------------------------------------------------------

bool isImagePath(const fs::path& path) {
  std::string extension = path.extension().string();
  std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return extension == ".png" || extension == ".jpg" || extension == ".jpeg" || extension == ".bmp" ||
         extension == ".tif" || extension == ".tiff";
}

double imageTimestampSeconds(const fs::path& path) {
  // Python: value = int(stem) if stem.isdigit() else float(stem); value * 1e-9 if value > 1e12.
  // Converting to double before scaling reproduces the Python value bit for bit.
  const std::string stem = path.stem().string();
  const bool digits =
      !stem.empty() && std::all_of(stem.begin(), stem.end(), [](unsigned char c) { return std::isdigit(c) != 0; });
  const double value = digits ? static_cast<double>(std::stoull(stem)) : std::stod(stem);
  return value > 1.0e12 ? value * 1.0e-9 : value;
}

std::vector<double> readPoseTimes(const fs::path& path) {
  std::ifstream input(path);
  if (!input) throw std::runtime_error("Failed to open pose file: " + path.string());
  std::vector<double> times;
  std::string line;
  while (std::getline(input, line)) {
    if (line.find_first_not_of(" \t\r") == std::string::npos || line.front() == '#') continue;
    std::istringstream row(line);
    std::vector<double> values;
    std::string field;
    while (values.size() < 8 && row >> field) {
      try {
        size_t used = 0;
        values.push_back(std::stod(field, &used));
        if (used != field.size()) break;
      } catch (const std::exception&) {
        break;
      }
    }
    if (values.size() == 8) times.push_back(values[0]);
  }
  if (times.empty()) throw std::runtime_error("Pose file has no valid rows: " + path.string());
  std::sort(times.begin(), times.end());
  return times;
}

double nearestPoseOffset(const std::vector<double>& pose_times, double timestamp) {
  const auto next = std::lower_bound(pose_times.begin(), pose_times.end(), timestamp);
  double best = next == pose_times.end() ? std::nan("") : *next;
  if (next != pose_times.begin()) {
    const double previous = *(next - 1);
    if (std::isnan(best) || std::abs(previous - timestamp) < std::abs(best - timestamp)) best = previous;
  }
  return best - timestamp;
}

std::vector<Frame> selectFrames(const fs::path& dataset_root,
                                const std::string& name,
                                int n_skip,
                                double pose_max_dt,
                                bool skip_unposed_images,
                                int max_frames) {
  const fs::path image_dir = dataset_root / (name + "_images") / "camera_left_image_raw";
  if (!fs::is_directory(image_dir)) throw std::runtime_error("Image directory does not exist: " + image_dir.string());
  std::vector<fs::path> images;
  for (const auto& entry : fs::directory_iterator(image_dir)) {
    if (entry.is_regular_file() && isImagePath(entry.path())) images.push_back(entry.path());
  }
  std::sort(images.begin(), images.end(), [](const fs::path& a, const fs::path& b) {
    return a.filename().string() < b.filename().string();
  });
  if (images.empty()) throw std::runtime_error("No images found in: " + image_dir.string());
  const std::vector<double> pose_times = readPoseTimes(dataset_root / (name + ".txt"));

  std::vector<std::pair<Frame, double>> aligned;
  for (const fs::path& image : images) {
    const double timestamp = imageTimestampSeconds(image);
    const double dt = nearestPoseOffset(pose_times, timestamp);
    if (skip_unposed_images && std::abs(dt) > pose_max_dt) continue;
    aligned.push_back({Frame{image, timestamp}, dt});
  }
  std::vector<Frame> frames;
  for (size_t i = 0; i < aligned.size(); i += static_cast<size_t>(n_skip)) {
    if (std::abs(aligned[i].second) > pose_max_dt) {
      throw std::runtime_error("Nearest pose is " + std::to_string(aligned[i].second) + " s from image " +
                               aligned[i].first.image.string() +
                               ", exceeding --pose-max-dt; pass --skip-unposed-images to discard such images");
    }
    frames.push_back(aligned[i].first);
  }
  if (max_frames > 0 && frames.size() > static_cast<size_t>(max_frames)) frames.resize(static_cast<size_t>(max_frames));
  return frames;
}

// ---------------------------------------------------------------------------
// Descriptor cache: <dir>/<dataset>.casevpr
// ---------------------------------------------------------------------------

constexpr char kCacheMagic[8] = {'C', 'A', 'S', 'E', 'V', 'P', 'R', '1'};

uint64_t selectionHash(const std::vector<Frame>& frames) {
  // FNV-1a over the absolute image paths, each followed by '\n'.
  uint64_t hash = 1469598103934665603ULL;
  const auto add = [&](unsigned char byte) {
    hash ^= byte;
    hash *= 1099511628211ULL;
  };
  for (const Frame& frame : frames) {
    for (const char c : fs::absolute(frame.image).lexically_normal().string()) add(static_cast<unsigned char>(c));
    add('\n');
  }
  return hash;
}

std::string modelTag(const fs::path& backbone, const fs::path& encoder) {
  const auto describe = [](const fs::path& path) {
    return path.filename().string() + ":" + std::to_string(fs::exists(path) ? fs::file_size(path) : 0);
  };
  return "tensorrt " + describe(backbone) + " " + describe(encoder);
}

// Layout: magic, uint64 selection hash, uint32 frames, uint32 dim, uint32 tag length,
// tag, then per frame uint8 has_sequence, the frame descriptor, and the sequence
// descriptor (zeros when absent), all little-endian float32.
void writeCache(const fs::path& path, uint64_t hash, const std::string& tag, const DatasetDescriptors& descriptors) {
  const uint32_t frames = static_cast<uint32_t>(descriptors.frame.size());
  const uint32_t dim = frames > 0 ? static_cast<uint32_t>(descriptors.frame.front().cols) : 0;
  const fs::path temporary = path.string() + ".tmp";
  {
    std::ofstream output(temporary, std::ios::binary);
    if (!output) throw std::runtime_error("Failed to write descriptor cache: " + temporary.string());
    const uint32_t tag_length = static_cast<uint32_t>(tag.size());
    output.write(kCacheMagic, sizeof(kCacheMagic));
    output.write(reinterpret_cast<const char*>(&hash), sizeof(hash));
    output.write(reinterpret_cast<const char*>(&frames), sizeof(frames));
    output.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
    output.write(reinterpret_cast<const char*>(&tag_length), sizeof(tag_length));
    output.write(tag.data(), tag_length);
    const std::vector<float> zeros(dim, 0.0f);
    for (uint32_t i = 0; i < frames; ++i) {
      const uint8_t has_sequence = descriptors.sequence[i].empty() ? 0 : 1;
      output.write(reinterpret_cast<const char*>(&has_sequence), 1);
      output.write(reinterpret_cast<const char*>(descriptors.frame[i].ptr<float>()), dim * sizeof(float));
      const float* sequence = has_sequence ? descriptors.sequence[i].ptr<float>() : zeros.data();
      output.write(reinterpret_cast<const char*>(sequence), dim * sizeof(float));
    }
    if (!output) throw std::runtime_error("Failed to write descriptor cache: " + temporary.string());
  }
  fs::rename(temporary, path);
}

std::optional<DatasetDescriptors> readCache(const fs::path& path,
                                            uint64_t hash,
                                            size_t frames,
                                            const std::optional<std::string>& required_tag,
                                            std::string& tag) {
  std::ifstream input(path, std::ios::binary);
  if (!input) return std::nullopt;
  char magic[sizeof(kCacheMagic)];
  uint64_t stored_hash = 0;
  uint32_t stored_frames = 0;
  uint32_t dim = 0;
  uint32_t tag_length = 0;
  input.read(magic, sizeof(magic));
  input.read(reinterpret_cast<char*>(&stored_hash), sizeof(stored_hash));
  input.read(reinterpret_cast<char*>(&stored_frames), sizeof(stored_frames));
  input.read(reinterpret_cast<char*>(&dim), sizeof(dim));
  input.read(reinterpret_cast<char*>(&tag_length), sizeof(tag_length));
  if (!input || std::memcmp(magic, kCacheMagic, sizeof(magic)) != 0 || tag_length > 4096) return std::nullopt;
  tag.assign(tag_length, '\0');
  input.read(tag.data(), tag_length);
  if (!input || stored_hash != hash || stored_frames != frames || dim == 0) return std::nullopt;
  if (required_tag && tag != *required_tag) return std::nullopt;

  DatasetDescriptors descriptors;
  for (uint32_t i = 0; i < stored_frames; ++i) {
    uint8_t has_sequence = 0;
    cv::Mat frame(1, static_cast<int>(dim), CV_32F);
    cv::Mat sequence(1, static_cast<int>(dim), CV_32F);
    input.read(reinterpret_cast<char*>(&has_sequence), 1);
    input.read(reinterpret_cast<char*>(frame.ptr<float>()), dim * sizeof(float));
    input.read(reinterpret_cast<char*>(sequence.ptr<float>()), dim * sizeof(float));
    if (!input) return std::nullopt;
    descriptors.frame.push_back(frame);
    descriptors.sequence.push_back(has_sequence ? sequence : cv::Mat());
  }
  return descriptors;
}

// ---------------------------------------------------------------------------
// Encoding.
// ---------------------------------------------------------------------------

DatasetDescriptors encodeTraversal(xfeat::CaseVprTRT& model, const std::vector<Frame>& frames) {
  DatasetDescriptors descriptors;
  model.reset_stream();
  const size_t batch = static_cast<size_t>(model.get_max_batch());
  const auto start = std::chrono::steady_clock::now();
  for (size_t begin = 0; begin < frames.size(); begin += batch) {
    const size_t end = std::min(frames.size(), begin + batch);
    std::vector<cv::Mat> images(end - begin);
    cv::parallel_for_(cv::Range(0, static_cast<int>(images.size())), [&](const cv::Range& range) {
      for (int i = range.start; i < range.end; ++i) {
        // LoopDetector reads images with cv2.imread(IMREAD_COLOR).
        images[i] = cv::imread(frames[begin + i].image.string(), cv::IMREAD_COLOR);
      }
    });
    for (size_t i = 0; i < images.size(); ++i) {
      if (images[i].empty()) throw std::runtime_error("Failed to read image: " + frames[begin + i].image.string());
    }
    for (const cv::Mat& tokens : model.extract_tokens(images)) {
      auto result = model.process_frame_tokens(tokens);
      descriptors.frame.push_back(result.frame_descriptor);
      descriptors.sequence.push_back(result.sequence_descriptor);
    }
    if (end % 500 < batch || end == frames.size()) {
      std::printf(
          "    encoded %zu/%zu (%.1f frames/s)\n", end, frames.size(), end / std::max(secondsSince(start), 1e-9));
      std::fflush(stdout);
    }
  }
  return descriptors;
}

void writeDetections(const fs::path& path, const std::vector<Detection>& detections) {
  if (path.has_parent_path()) fs::create_directories(path.parent_path());
  std::ofstream output(path);
  if (!output) throw std::runtime_error("Failed to write detections: " + path.string());
  output << "database,first_dataset,second_dataset,first_image,second_image,tf_value,score\n";
  char numbers[64];
  for (const Detection& detection : detections) {
    // The Python driver's f"{value:.9g}" formatting.
    std::snprintf(numbers, sizeof(numbers), "%.9g,%.9g", static_cast<double>(detection.tf_value), detection.score);
    output << detection.database << ',' << detection.first_dataset << ',' << detection.second_dataset << ','
           << detection.first_image.string() << ',' << detection.second_image.string() << ',' << numbers << '\n';
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    fs::path dataset_root = "/data/graco";
    std::vector<std::string> datasets = {"ground-01", "ground-02", "ground-03", "ground-04", "ground-05", "ground-06"};
    std::vector<std::string> databases = {"inter", "intra"};
    int n_skip = 5;
    double pose_max_dt = 0.02;
    int max_frames = 0;
    fs::path backbone_engine = "onnx_model/trt/casevpr_322_backbone_fp16.engine";
    fs::path encoder_engine = "onnx_model/trt/casevpr_322_encoder_fp32.engine";
    fs::path cache_dir;
    fs::path output = "output/casevpr_seq2frame_trt/casevpr_detections.csv";
    xfeat::CaseVprBackend::Params backend_params;

    po::options_description options(
        "CaseVPR seq2frame matching (TensorRT CaseNet + C++ AdaptSeq-V2 back-end); writes a detections CSV for "
        "jist_mixvpr_recall_example --external-detections-csv");
    // clang-format off
    options.add_options()
      ("help,h", "show this help")
      ("dataset-root", po::value(&dataset_root)->default_value(dataset_root), "dataset root")
      ("datasets", po::value(&datasets)->multitoken()->default_value(datasets, "ground-01 ... ground-06"), "datasets")
      ("databases", po::value(&databases)->multitoken()->default_value(databases, "inter intra"),
       "reference databases: inter (dataset i -> later dataset j) and/or intra (online, time-excluded)")
      ("n-skip", po::value(&n_skip)->default_value(n_skip), "keep every n-th image")
      ("pose-max-dt", po::value(&pose_max_dt)->default_value(pose_max_dt), "max image-to-pose time offset (s)")
      ("skip-unposed-images", po::bool_switch(), "drop images without a pose within --pose-max-dt")
      ("max-frames", po::value(&max_frames)->default_value(max_frames), "limit frames per dataset; 0 = all")
      ("min-time-separation", po::value(&backend_params.min_time_separation)
          ->default_value(backend_params.min_time_separation), "intra: seconds between query and reference")
      ("backbone-engine", po::value(&backbone_engine)->default_value(backbone_engine), "CaseVPR backbone engine")
      ("encoder-engine", po::value(&encoder_engine)->default_value(encoder_engine), "CaseVPR encoder engine")
      ("descriptor-cache-dir", po::value(&cache_dir), "reuse or store per-dataset descriptors here")
      ("cache-only", po::bool_switch(),
       "load every dataset from --descriptor-cache-dir whatever model wrote it; never run the engines")
      ("ds", po::value(&backend_params.ds)->default_value(backend_params.ds), "query frames per search")
      ("matching-k", po::value(&backend_params.matching_k)->default_value(backend_params.matching_k),
       "retrieved sequences")
      ("matching-kk", po::value(&backend_params.matching_kk)->default_value(backend_params.matching_kk),
       "AdaptSeq-V2 neighbourhood")
      ("stp-gap", po::value(&backend_params.stp_gap)->default_value(backend_params.stp_gap), "start-point gap")
      ("output", po::value(&output)->default_value(output), "detections CSV");
    // clang-format on
    po::variables_map arguments;
    po::store(po::parse_command_line(argc, argv, options), arguments);
    if (arguments.count("help")) {
      std::cout << options << "\n";
      return 0;
    }
    po::notify(arguments);
    const bool skip_unposed_images = arguments["skip-unposed-images"].as<bool>();
    const bool cache_only = arguments["cache-only"].as<bool>();
    if (n_skip <= 0 || max_frames < 0) throw std::invalid_argument("--n-skip must be positive, --max-frames >= 0");
    for (const std::string& database : databases) {
      if (database != "inter" && database != "intra") throw std::invalid_argument("Unknown database: " + database);
    }
    if (cache_only && cache_dir.empty()) throw std::invalid_argument("--cache-only needs --descriptor-cache-dir");
    // Python resolves the root, so the detection image paths are identical.
    dataset_root = fs::weakly_canonical(fs::absolute(dataset_root));

    std::vector<std::vector<Frame>> frames;
    std::printf("Frame selection (same rules as jist_mixvpr_recall_example)\n");
    for (const std::string& name : datasets) {
      frames.push_back(selectFrames(dataset_root, name, n_skip, pose_max_dt, skip_unposed_images, max_frames));
      std::printf("  %-12s %6zu frames\n", name.c_str(), frames.back().size());
    }

    // Descriptors of every dataset, from the cache or the engines.
    const std::string tag = modelTag(backbone_engine, encoder_engine);
    if (!cache_dir.empty()) fs::create_directories(cache_dir);
    std::unique_ptr<xfeat::CaseVprTRT> model;
    std::vector<DatasetDescriptors> descriptors(datasets.size());
    const auto encode_start = std::chrono::steady_clock::now();
    for (size_t d = 0; d < datasets.size(); ++d) {
      const uint64_t hash = selectionHash(frames[d]);
      const fs::path cache_path = cache_dir.empty() ? fs::path() : cache_dir / (datasets[d] + ".casevpr");
      if (!cache_dir.empty()) {
        std::string stored_tag;
        auto cached = readCache(cache_path,
                                hash,
                                frames[d].size(),
                                cache_only ? std::nullopt : std::optional<std::string>(tag),
                                stored_tag);
        if (cached) {
          std::printf(
              "  %s: descriptors from %s (%s)\n", datasets[d].c_str(), cache_path.string().c_str(), stored_tag.c_str());
          descriptors[d] = std::move(*cached);
          continue;
        }
        if (cache_only)
          throw std::runtime_error("No usable descriptor cache for this frame selection: " + cache_path.string());
      }
      if (!model) {
        xfeat::CaseVprTRT::Params params;
        params.model_path = backbone_engine.string();
        params.encoder_model_path = encoder_engine.string();
        model = std::make_unique<xfeat::CaseVprTRT>(params);
        if (model->get_seq_length() != backend_params.seq_length) {
          throw std::runtime_error("The encoder engine window does not match the back-end seq_length");
        }
      }
      std::printf("  %s: encoding %zu frames\n", datasets[d].c_str(), frames[d].size());
      descriptors[d] = encodeTraversal(*model, frames[d]);
      if (!cache_dir.empty()) writeCache(cache_path, hash, tag, descriptors[d]);
    }
    model.reset();  // release GPU memory
    std::printf("Descriptors ready (%.0f s)\n", secondsSince(encode_start));

    std::vector<Detection> detections;
    const auto match_start = std::chrono::steady_clock::now();
    xfeat::CaseVprBackend backend(backend_params);
    const auto has = [&](const char* database) {
      return std::find(databases.begin(), databases.end(), database) != databases.end();
    };
    if (has("inter")) {
      for (size_t r = 0; r < datasets.size(); ++r) {
        for (size_t q = r + 1; q < datasets.size(); ++q) {
          const auto start = std::chrono::steady_clock::now();
          backend.set_reference(descriptors[r].frame, descriptors[r].sequence);
          size_t found = 0;
          for (size_t k = 0; k < frames[q].size(); ++k) {
            const auto match = backend.add_frame(descriptors[q].frame[k], descriptors[q].sequence[k], 0.0);
            if (!match) continue;
            detections.push_back({"inter",
                                  datasets[r],
                                  datasets[q],
                                  frames[r][match->reference_index].image,
                                  frames[q][k].image,
                                  match->tf_value,
                                  backend.score(*match)});
            ++found;
          }
          std::printf("[inter] reference %s <- query %s: %zu matches (%.1f s)\n",
                      datasets[r].c_str(),
                      datasets[q].c_str(),
                      found,
                      secondsSince(start));
          std::fflush(stdout);
        }
      }
    }
    if (has("intra")) {
      for (size_t d = 0; d < datasets.size(); ++d) {
        const auto start = std::chrono::steady_clock::now();
        backend.reset();
        size_t found = 0;
        for (size_t k = 0; k < frames[d].size(); ++k) {
          const auto match =
              backend.add_frame(descriptors[d].frame[k], descriptors[d].sequence[k], frames[d][k].timestamp);
          if (!match) continue;
          const Frame& reference = frames[d][match->reference_index];
          if (frames[d][k].timestamp - reference.timestamp < backend_params.min_time_separation) {
            throw std::logic_error("Online CaseVPR search returned a match inside the exclusion window");
          }
          detections.push_back({"intra",
                                datasets[d],
                                datasets[d],
                                reference.image,
                                frames[d][k].image,
                                match->tf_value,
                                backend.score(*match)});
          ++found;
        }
        std::printf(
            "[intra] online loop over %s: %zu matches (%.1f s)\n", datasets[d].c_str(), found, secondsSince(start));
        std::fflush(stdout);
      }
    }
    if (detections.empty()) throw std::runtime_error("CaseVPR produced no detections");
    writeDetections(output, detections);
    std::printf("\nWrote %zu CaseVPR detections to %s (matching %.0f s)\n",
                detections.size(),
                output.string().c_str(),
                secondsSince(match_start));
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << "\n";
    return 1;
  }
}
