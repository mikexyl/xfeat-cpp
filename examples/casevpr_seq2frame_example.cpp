// CaseVPR sequence-to-frame matching with the TensorRT encoder and the C++ back-end.
//
// The C++ counterpart of python/eval_casevpr_seq2frame.py: the same frame selection,
// the same inter (reference traversal -> query traversal) and intra (online,
// time-excluded) databases, and the same detections CSV, which
// jist_mixvpr_recall_example --external-detections-csv scores. The Python driver
// runs this executable when given --implementation tensorrt.
//
// --n-seq N spreads CaseNet's seq_length-frame window over the last N retained
// images with jist_mixvpr_recall_example's frame offsets, so that CaseVPR sees
// the same time span as the grouped methods at n_seq = N. Every frame is still
// a query; see WindowedSeq2Frame for the search.
//
// --group-queries runs CaseVPR the way the grouped methods run: CaseNet runs once
// per non-overlapping group of N retained images, on the seq_length images at the
// same offsets inside the group, and each group is one query; see encodeGroups().
// With --network jist the same per-group back-end runs on JIST's sequence and
// frame descriptors instead of CaseNet's.
//
// --report-pair path-best (with --n-seq) changes only the reported frame pair:
// the AdaptSeq-V2 path pairs every query frame of the window with a database
// frame, and CaseVPR reports the pair at the query's last frame. path-best
// reports the pair on the path with the smallest cosine distance instead, so
// that both ends can move. Candidates, the winning path and its score are unchanged.

#include <algorithm>
#include <boost/program_options.hpp>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <opencv2/imgcodecs.hpp>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "xfeat-cpp/place_recognition/casevpr_backend.h"
#include "xfeat-cpp/place_recognition/casevpr_trt.h"
#include "xfeat-cpp/place_recognition/jist_trt.h"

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
  // --all-candidates only.
  fs::path retrieved_image;
  double sequence_similarity = 0.0;
  bool best = true;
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

// Frames of a window spread over n_seq retained images, as offsets from its
// oldest image: jist_mixvpr_recall_example's jistFrameOffsets(). The first and
// last images are always included; n_seq = seq_length gives consecutive frames.
std::vector<int> windowOffsets(int n_seq, int seq_length) {
  std::vector<int> offsets;
  for (int frame = 0; frame < seq_length; ++frame) {
    offsets.push_back(seq_length == 1 ? n_seq - 1
                                      : static_cast<int>(std::llround(static_cast<double>(frame) * (n_seq - 1) /
                                                                      static_cast<double>(seq_length - 1))));
  }
  return offsets;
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

std::string describeEngine(const fs::path& path) {
  return path.filename().string() + ":" + std::to_string(fs::exists(path) ? fs::file_size(path) : 0);
}

std::string modelTag(const fs::path& backbone, const fs::path& encoder) {
  return "tensorrt " + describeEngine(backbone) + " " + describeEngine(encoder);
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
// Backbone token cache: <dir>/<dataset>.tokens
//
// The tokens do not depend on the window, so --n-seq runs only rerun the encoder.
// Layout: magic, uint64 selection hash, uint32 frames, uint32 token rows, uint32
// token columns, uint32 tag length, tag, then every frame's tokens as
// little-endian float32.
// ---------------------------------------------------------------------------

constexpr char kTokenCacheMagic[8] = {'C', 'V', 'P', 'R', 'T', 'O', 'K', '1'};

void writeTokenCache(const fs::path& path, uint64_t hash, const std::string& tag, const std::vector<cv::Mat>& tokens) {
  const uint32_t frames = static_cast<uint32_t>(tokens.size());
  const uint32_t rows = frames > 0 ? static_cast<uint32_t>(tokens.front().rows) : 0;
  const uint32_t cols = frames > 0 ? static_cast<uint32_t>(tokens.front().cols) : 0;
  const fs::path temporary = path.string() + ".tmp";
  {
    std::ofstream output(temporary, std::ios::binary);
    if (!output) throw std::runtime_error("Failed to write token cache: " + temporary.string());
    const uint32_t tag_length = static_cast<uint32_t>(tag.size());
    output.write(kTokenCacheMagic, sizeof(kTokenCacheMagic));
    output.write(reinterpret_cast<const char*>(&hash), sizeof(hash));
    output.write(reinterpret_cast<const char*>(&frames), sizeof(frames));
    output.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
    output.write(reinterpret_cast<const char*>(&cols), sizeof(cols));
    output.write(reinterpret_cast<const char*>(&tag_length), sizeof(tag_length));
    output.write(tag.data(), tag_length);
    for (const cv::Mat& frame : tokens) {
      if (frame.type() != CV_32F || frame.rows != static_cast<int>(rows) || frame.cols != static_cast<int>(cols) ||
          !frame.isContinuous()) {
        throw std::invalid_argument("Token cache frames must be continuous CV_32F matrices of one size");
      }
      output.write(reinterpret_cast<const char*>(frame.ptr<float>()), static_cast<std::streamsize>(frame.total()) * 4);
    }
    if (!output) throw std::runtime_error("Failed to write token cache: " + temporary.string());
  }
  fs::rename(temporary, path);
}

std::optional<std::vector<cv::Mat>> readTokenCache(const fs::path& path,
                                                   uint64_t hash,
                                                   size_t frames,
                                                   const std::string& tag) {
  std::ifstream input(path, std::ios::binary);
  if (!input) return std::nullopt;
  char magic[sizeof(kTokenCacheMagic)];
  uint64_t stored_hash = 0;
  uint32_t stored_frames = 0;
  uint32_t rows = 0;
  uint32_t cols = 0;
  uint32_t tag_length = 0;
  input.read(magic, sizeof(magic));
  input.read(reinterpret_cast<char*>(&stored_hash), sizeof(stored_hash));
  input.read(reinterpret_cast<char*>(&stored_frames), sizeof(stored_frames));
  input.read(reinterpret_cast<char*>(&rows), sizeof(rows));
  input.read(reinterpret_cast<char*>(&cols), sizeof(cols));
  input.read(reinterpret_cast<char*>(&tag_length), sizeof(tag_length));
  if (!input || std::memcmp(magic, kTokenCacheMagic, sizeof(magic)) != 0 || tag_length > 4096) return std::nullopt;
  std::string stored_tag(tag_length, '\0');
  input.read(stored_tag.data(), tag_length);
  if (!input || stored_hash != hash || stored_frames != frames || stored_tag != tag || rows == 0 || cols == 0) {
    return std::nullopt;
  }
  std::vector<cv::Mat> tokens;
  tokens.reserve(stored_frames);
  for (uint32_t i = 0; i < stored_frames; ++i) {
    cv::Mat frame(static_cast<int>(rows), static_cast<int>(cols), CV_32F);
    input.read(reinterpret_cast<char*>(frame.ptr<float>()), static_cast<std::streamsize>(frame.total()) * 4);
    if (!input) return std::nullopt;
    tokens.push_back(frame);
  }
  return tokens;
}

// ---------------------------------------------------------------------------
// Encoding.
// ---------------------------------------------------------------------------

// Backbone tokens of every frame of a traversal.
std::vector<cv::Mat> extractTraversalTokens(xfeat::CaseVprTRT& model, const std::vector<Frame>& frames) {
  std::vector<cv::Mat> tokens;
  tokens.reserve(frames.size());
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
    for (cv::Mat& frame_tokens : model.extract_tokens(images)) tokens.push_back(std::move(frame_tokens));
    if (end % 500 < batch || end == frames.size()) {
      std::printf(
          "    backbone %zu/%zu (%.1f frames/s)\n", end, frames.size(), end / std::max(secondsSince(start), 1e-9));
      std::fflush(stdout);
    }
  }
  return tokens;
}

// CaseVPR's streaming front-end (CaseVprTRT::process_frame()) over a traversal.
DatasetDescriptors encodeTraversal(xfeat::CaseVprTRT& model, const std::vector<cv::Mat>& tokens) {
  DatasetDescriptors descriptors;
  model.reset_stream();
  for (const cv::Mat& frame_tokens : tokens) {
    auto result = model.process_frame_tokens(frame_tokens);
    descriptors.frame.push_back(result.frame_descriptor);
    descriptors.sequence.push_back(result.sequence_descriptor);
  }
  return descriptors;
}

// The streaming front-end with the window spread over n_seq frames (--n-seq): once
// n_seq frames were seen, frame t is encoded together with the frames
// t - n_seq + 1 + offsets[k] (oldest first, the last one is t), its frame
// descriptor is t's and its sequence descriptor the window's. Earlier frames get
// their single-image descriptor and no sequence descriptor. With consecutive
// offsets this is encodeTraversal().
DatasetDescriptors encodeWindows(xfeat::CaseVprTRT& model,
                                 const std::vector<cv::Mat>& tokens,
                                 const std::vector<int>& offsets) {
  const size_t span = static_cast<size_t>(offsets.back()) + 1;
  DatasetDescriptors descriptors;
  std::vector<cv::Mat> window(offsets.size());
  const auto start = std::chrono::steady_clock::now();
  for (size_t t = 0; t < tokens.size(); ++t) {
    if (t + 1 < span) {
      descriptors.frame.push_back(model.encode({tokens[t]}).frame_descriptors);
      descriptors.sequence.emplace_back();
      continue;
    }
    for (size_t k = 0; k < offsets.size(); ++k) window[k] = tokens[t + 1 - span + static_cast<size_t>(offsets[k])];
    const auto result = model.encode(window);
    descriptors.frame.push_back(result.frame_descriptors.row(result.frame_descriptors.rows - 1).clone());
    descriptors.sequence.push_back(result.sequence_descriptor);
  }
  std::printf(
      "    encoded %zu windows (%.1f frames/s)\n", tokens.size(), tokens.size() / std::max(secondsSince(start), 1e-9));
  std::fflush(stdout);
  return descriptors;
}

// --group-queries: one network run (CaseNet's backbone and encoder, or JIST) per
// non-overlapping group of n_seq retained frames, on the frames at the window
// offsets inside the group, as JistTRT runs once per group on the same frames in
// jist_mixvpr_recall_example. Groups are that benchmark's: frames
// [k * n_seq, (k + 1) * n_seq) of each traversal; a trailing partial group is
// dropped. No other frame is read.
//
// The result is the back-end's database in row space: seq_length rows per group,
// in time order. Each row is a frame descriptor from its group's run; the group's
// last row also holds the group's sequence descriptor, so it is the group's query.
struct GroupedTraversal {
  DatasetDescriptors rows;
  std::vector<Frame> frames;  // the frame of each row
  size_t network_runs = 0;
};

// Network: CaseVprTRT or JistTRT, whose infer_with_frame_descriptors() returns the
// sequence descriptor and one frame descriptor per image.
template <typename Network>
GroupedTraversal encodeGroups(Network& model,
                              const std::vector<Frame>& frames,
                              int n_seq,
                              const std::vector<int>& offsets) {
  if (n_seq <= 0 || offsets.empty() || offsets.front() != 0 || offsets.back() != n_seq - 1) {
    throw std::invalid_argument("encodeGroups needs offsets spanning exactly n_seq frames");
  }
  const size_t group_size = static_cast<size_t>(n_seq);
  const size_t window = offsets.size();
  const size_t groups = frames.size() / group_size;
  GroupedTraversal grouped;
  // Images are decoded in parallel a chunk of groups at a time; the network still
  // runs once per group.
  constexpr size_t kChunkGroups = 64;
  std::vector<cv::Mat> images;
  const auto start = std::chrono::steady_clock::now();
  for (size_t chunk = 0; chunk < groups; chunk += kChunkGroups) {
    const size_t chunk_end = std::min(groups, chunk + kChunkGroups);
    images.assign((chunk_end - chunk) * window, cv::Mat());
    const auto frame_of = [&](size_t i) -> const Frame& {
      return frames[(chunk + i / window) * group_size + static_cast<size_t>(offsets[i % window])];
    };
    cv::parallel_for_(cv::Range(0, static_cast<int>(images.size())), [&](const cv::Range& range) {
      for (int i = range.start; i < range.end; ++i)
        images[i] = cv::imread(frame_of(i).image.string(), cv::IMREAD_COLOR);
    });
    for (size_t g = chunk; g < chunk_end; ++g) {
      const size_t first = (g - chunk) * window;
      std::vector<cv::Mat> group_images(images.begin() + first, images.begin() + first + window);
      for (size_t k = 0; k < window; ++k) {
        if (group_images[k].empty())
          throw std::runtime_error("Failed to read image: " + frame_of(first + k).image.string());
        grouped.frames.push_back(frame_of(first + k));
      }
      const auto result = model.infer_with_frame_descriptors(group_images);
      ++grouped.network_runs;
      if (result.frame_descriptors.rows != static_cast<int>(window) || result.sequence_descriptor.rows != 1) {
        throw std::runtime_error("The network returned the wrong number of descriptors");
      }
      for (int k = 0; k < result.frame_descriptors.rows; ++k) {
        grouped.rows.frame.push_back(result.frame_descriptors.row(k).clone());
        grouped.rows.sequence.push_back(k + 1 == result.frame_descriptors.rows ? result.sequence_descriptor.clone()
                                                                               : cv::Mat());
      }
    }
  }
  std::printf("    %zu groups of %d frames: %zu network runs on %zu images (%.1f groups/s)\n",
              groups,
              n_seq,
              grouped.network_runs,
              grouped.frames.size(),
              groups / std::max(secondsSince(start), 1e-9));
  std::fflush(stdout);
  return grouped;
}

// ---------------------------------------------------------------------------
// Sequence-to-frame search for windows spread over n_seq frames (--n-seq).
//
// CaseVprBackend's search, computed per query from the descriptors instead of
// from the incremental difference matrix, so that the query columns can be the
// frames of a spread window. For a query frame q:
//
// 1. retrieve the matching_k nearest database sequence descriptors (L2);
// 2. AdaptSeq-V2 over cosine distances between database frames (rows) and the
//    frames of q's window (columns): the start is the cheapest cell between the
//    n_seq database frames the retrieved sequence's window spans and the query
//    columns; the path then extends through every column and may advance up to
//    (matching_kk - 1) database rows per query frame between two columns, the
//    upstream neighbourhood scaled by the column spacing;
// 3. report the path with the lowest summed distance (tf_value), matched to its
//    row in the last column, q itself.
//
// --group-queries runs this search in encodeGroups()' row space with consecutive
// offsets: each group's last row is a query whose columns are its group's rows, a
// retrieved group's start block is its seq_length rows, and the neighbourhood is
// upstream's matching_kk rows, since rows and columns are subsampled alike.
//
// The databases and their limits are CaseVprBackend's. With consecutive windows
// (n_seq = seq_length) this is CaseVprBackend's search, except that upstream
// stores halved distances for the last ds reference rows during the first
// queries of a two-traversal search.
// ---------------------------------------------------------------------------

// One AdaptSeq-V2 candidate of a query: each of the matching_k retrieved
// sequences gives one; seq2frame reports the best (lowest tf_value) only.
struct WindowMatch {
  size_t query_index = 0;
  size_t reference_index = 0;
  float tf_value = 0.0f;
  size_t retrieved_index = 0;        // last row of the retrieved database sequence
  double sequence_similarity = 0.0;  // cosine similarity of the two sequence descriptors
  bool best = false;
  // The AdaptSeq-V2 path, oldest query frame first: the database row, query row and
  // cosine distance of each cell. reference_index and query_index are its last cell.
  std::vector<int> path_rows;
  std::vector<int> path_columns;
  std::vector<float> path_distances;
};

// The frame pair a match reports, as (database row, query row). CaseVPR reports
// the path's last cell; with path_best, the cell with the smallest distance among
// those `accept` allows (the last cell is always allowed, as the search returned it).
template <typename Accept>
std::pair<size_t, size_t> reportedPair(const WindowMatch& match, bool path_best, const Accept& accept) {
  if (!path_best) return {match.reference_index, match.query_index};
  size_t best = match.path_rows.size() - 1;
  for (size_t c = 0; c + 1 < match.path_rows.size(); ++c) {
    if (match.path_distances[c] < match.path_distances[best] && accept(match.path_rows[c], match.path_columns[c])) {
      best = c;
    }
  }
  return {static_cast<size_t>(match.path_rows[best]), static_cast<size_t>(match.path_columns[best])};
}

class WindowedSeq2Frame {
 public:
  WindowedSeq2Frame(const xfeat::CaseVprBackend::Params& params, std::vector<int> offsets)
      : params_(params), offsets_(std::move(offsets)) {
    if (offsets_.empty() || static_cast<int>(offsets_.size()) != params_.ds || params_.ds != params_.seq_length) {
      throw std::invalid_argument("--n-seq needs ds == seq_length == the number of window frames");
    }
    if (offsets_.front() != 0 || !std::is_sorted(offsets_.begin(), offsets_.end()) ||
        std::adjacent_find(offsets_.begin(), offsets_.end()) != offsets_.end()) {
      throw std::invalid_argument("Window offsets must start at 0 and increase");
    }
    span_ = offsets_.back() + 1;
  }

  double score(float tf_value) const { return 1.0 - static_cast<double>(tf_value) / params_.ds; }

  // Two-traversal search (CaseVprBackend::set_reference()): every query frame with
  // a full window is searched against all reference frames.
  std::vector<WindowMatch> searchReference(const DatasetDescriptors& reference, const DatasetDescriptors& query) const {
    const Database database(reference);
    const int rows = static_cast<int>(reference.frame.size());
    if (rows <= params_.ds) throw std::invalid_argument("The reference traversal needs more than ds frames");
    const int sequence_count = static_cast<int>(database.sequence_rows.size());
    if (rows <= minimumRows() || sequence_count < params_.matching_k) return {};
    const std::vector<float> query_norms = normsOf(query.frame);
    return searchAll(query.frame.size(), [&](int q) -> std::vector<WindowMatch> {
      if (query.sequence[q].empty()) return {};
      return search(database, query, query_norms, q, sequence_count, rows);
    });
  }

  // Online search (CaseVprBackend without a reference): the database is the
  // traversal's frames older than its last ds frames, searched only where they are
  // at least min_time_separation older than the query and outside its window.
  std::vector<WindowMatch> searchOnline(const DatasetDescriptors& traversal,
                                        const std::vector<double>& timestamps) const {
    if (timestamps.size() != traversal.frame.size() || !std::is_sorted(timestamps.begin(), timestamps.end())) {
      throw std::invalid_argument("searchOnline needs one non-decreasing timestamp per frame");
    }
    const Database database(traversal);
    const int ds = params_.ds;
    return searchAll(traversal.frame.size(), [&](int q) -> std::vector<WindowMatch> {
      if (traversal.sequence[q].empty()) return {};
      const int row_count = q - ds + 1;
      if (row_count < 3 * ds) return {};  // min_search_range + nosearch_range
      int eligible_rows = static_cast<int>(std::upper_bound(timestamps.begin(),
                                                            timestamps.begin() + row_count,
                                                            timestamps[q] - params_.min_time_separation) -
                                           timestamps.begin());
      eligible_rows = std::min({eligible_rows, row_count - ds, q + 1 - span_});
      // CaseVPR's exclusion of the latest 3 * ds sequences, which end in the latest
      // 3 * ds rows when every row has one; stated in rows so that it also holds
      // for one sequence per group.
      const std::vector<int>& sequence_rows = database.sequence_rows;
      int sequence_count = 0;
      while (sequence_count < static_cast<int>(sequence_rows.size()) && sequence_rows[sequence_count] <= q - 3 * ds &&
             sequence_rows[sequence_count] < eligible_rows) {
        ++sequence_count;
      }
      if (eligible_rows <= minimumRows() || sequence_count < params_.matching_k) return {};
      return search(database, traversal, database.norms, q, sequence_count, eligible_rows);
    });
  }

 private:
  struct Database {
    explicit Database(const DatasetDescriptors& descriptors)
        : frames(descriptors.frame), sequences(descriptors.sequence), norms(normsOf(descriptors.frame)) {
      if (frames.size() != sequences.size()) throw std::invalid_argument("One sequence slot per frame is required");
      for (size_t row = 0; row < sequences.size(); ++row) {
        if (!sequences[row].empty()) sequence_rows.push_back(static_cast<int>(row));
      }
    }
    const std::vector<cv::Mat>& frames;
    const std::vector<cv::Mat>& sequences;
    std::vector<float> norms;
    std::vector<int> sequence_rows;  // frames with a sequence descriptor, ascending
  };

  xfeat::CaseVprBackend::Params params_;
  std::vector<int> offsets_;
  int span_ = 0;

  // Same minimum database size as CaseVprBackend (seqBackEnd.isDready()).
  int minimumRows() const { return params_.stp_gap * params_.matching_k + 2 * params_.ds + 14; }

  static std::vector<float> normsOf(const std::vector<cv::Mat>& rows) {
    std::vector<float> norms;
    norms.reserve(rows.size());
    for (const cv::Mat& row : rows) norms.push_back(static_cast<float>(cv::norm(row, cv::NORM_L2)));
    return norms;
  }

  // Queries are independent, so they run in parallel; matches come out in query order.
  template <typename SearchFrame>
  static std::vector<WindowMatch> searchAll(size_t frames, const SearchFrame& search_frame) {
    std::vector<std::vector<WindowMatch>> results(frames);
    std::exception_ptr failure;
    std::mutex failure_mutex;
    cv::parallel_for_(cv::Range(0, static_cast<int>(frames)), [&](const cv::Range& range) {
      try {
        for (int q = range.start; q < range.end; ++q) results[q] = search_frame(q);
      } catch (...) {
        const std::lock_guard<std::mutex> lock(failure_mutex);
        if (!failure) failure = std::current_exception();
      }
    });
    if (failure) std::rethrow_exception(failure);
    std::vector<WindowMatch> matches;
    for (const auto& result : results) matches.insert(matches.end(), result.begin(), result.end());
    return matches;
  }

  std::vector<WindowMatch> search(const Database& database,
                                  const DatasetDescriptors& query,
                                  const std::vector<float>& query_norms,
                                  int q,
                                  int sequence_count,
                                  int search_limit) const {
    const int ds = params_.ds;
    std::vector<int> columns(static_cast<size_t>(ds));  // query frames of q's window, oldest first
    for (int c = 0; c < ds; ++c) columns[c] = q + 1 - span_ + offsets_[c];
    if (columns.front() < 0) throw std::logic_error("WindowedSeq2Frame: query window starts before the traversal");
    // CaseVprBackend's cosine distance: 1 - dot / (|a| |b|) in float.
    const auto distance = [&](int row, int column) {
      const int frame = columns[column];
      const double dot = database.frames[row].dot(query.frame[frame]);
      return 1.0f - static_cast<float>(dot) / (database.norms[row] * query_norms[frame]);
    };
    // First minimum of a column over rows [first, last).
    const auto argmin_rows = [&](int first, int last, int column) {
      int best = first;
      float best_value = distance(first, column);
      for (int row = first + 1; row < last; ++row) {
        const float value = distance(row, column);
        if (value < best_value) {
          best = row;
          best_value = value;
        }
      }
      return best;
    };

    // 1. Nearest database sequences (faiss IndexFlatL2), ties to the older one.
    const cv::Mat& query_sequence = query.sequence[q];
    std::vector<double> sequence_distances(static_cast<size_t>(sequence_count));
    for (int i = 0; i < sequence_count; ++i) {
      sequence_distances[i] = cv::norm(database.sequences[database.sequence_rows[i]], query_sequence, cv::NORM_L2SQR);
    }
    std::vector<int> order(static_cast<size_t>(sequence_count));
    std::iota(order.begin(), order.end(), 0);
    const int k = std::min(params_.matching_k, sequence_count);
    std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int a, int b) {
      return sequence_distances[a] < sequence_distances[b] || (sequence_distances[a] == sequence_distances[b] && a < b);
    });
    order.resize(static_cast<size_t>(k));

    // 2. AdaptSeq-V2 from every retrieved sequence; the cheapest path wins.
    float best_score = std::numeric_limits<float>::infinity();
    std::vector<WindowMatch> candidates;
    size_t best_candidate = 0;
    const double query_sequence_norm = cv::norm(query_sequence);
    for (const int sequence : order) {
      const int end_row = database.sequence_rows[sequence];
      const int block_start = end_row + 1 - span_;
      if (block_start < 0 || end_row >= search_limit) {
        throw std::logic_error("WindowedSeq2Frame: retrieved sequence block is outside the searchable rows");
      }
      int start_row = -1;
      int start_column = -1;
      float start_value = std::numeric_limits<float>::infinity();
      for (int row = block_start; row <= end_row; ++row) {
        int column = 0;
        float column_value = distance(row, 0);
        for (int c = 1; c < ds; ++c) {
          const float value = distance(row, c);
          if (value < column_value) {
            column = c;
            column_value = value;
          }
        }
        if (column_value < start_value) {
          start_value = column_value;
          start_row = row;
          start_column = column;
        }
      }
      std::vector<int> path(static_cast<size_t>(ds), 0);
      path[start_column] = start_row;
      float score = start_value;
      for (int j = start_column; j > 0; --j) {
        const int reach = (params_.matching_kk - 1) * (offsets_[j] - offsets_[j - 1]) + 1;
        path[j - 1] = argmin_rows(std::max(0, path[j] + 1 - reach), path[j] + 1, j - 1);
        score += distance(path[j - 1], j - 1);
      }
      for (int j = start_column; j < ds - 1; ++j) {
        const int reach = (params_.matching_kk - 1) * (offsets_[j + 1] - offsets_[j]) + 1;
        path[j + 1] = argmin_rows(path[j], std::min(path[j] + reach, search_limit), j + 1);
        score += distance(path[j + 1], j + 1);
      }
      const cv::Mat& retrieved = database.sequences[end_row];
      WindowMatch candidate;
      candidate.query_index = static_cast<size_t>(q);
      candidate.reference_index = static_cast<size_t>(path.back());
      candidate.tf_value = score;
      candidate.retrieved_index = static_cast<size_t>(end_row);
      candidate.sequence_similarity = retrieved.dot(query_sequence) / (cv::norm(retrieved) * query_sequence_norm);
      candidate.path_rows = path;
      candidate.path_columns = columns;
      for (int c = 0; c < ds; ++c) candidate.path_distances.push_back(distance(path[c], c));
      candidates.push_back(std::move(candidate));
      if (score < best_score) {
        best_score = score;
        best_candidate = candidates.size() - 1;
      }
    }
    if (candidates.empty() || !std::isfinite(best_score)) return {};
    candidates[best_candidate].best = true;
    return candidates;
  }
};

void writeDetections(const fs::path& path, const std::vector<Detection>& detections, bool all_candidates) {
  if (path.has_parent_path()) fs::create_directories(path.parent_path());
  std::ofstream output(path);
  if (!output) throw std::runtime_error("Failed to write detections: " + path.string());
  output << "database,first_dataset,second_dataset,first_image,second_image,tf_value,score"
         << (all_candidates ? ",retrieved_image,sequence_similarity,best\n" : "\n");
  char numbers[64];
  for (const Detection& detection : detections) {
    // The Python driver's f"{value:.9g}" formatting.
    std::snprintf(numbers, sizeof(numbers), "%.9g,%.9g", static_cast<double>(detection.tf_value), detection.score);
    output << detection.database << ',' << detection.first_dataset << ',' << detection.second_dataset << ','
           << detection.first_image.string() << ',' << detection.second_image.string() << ',' << numbers;
    if (all_candidates) {
      std::snprintf(numbers, sizeof(numbers), "%.9g", detection.sequence_similarity);
      output << ',' << detection.retrieved_image.string() << ',' << numbers << ',' << (detection.best ? 1 : 0);
    }
    output << '\n';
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
    int n_seq = 0;
    fs::path backbone_engine = "onnx_model/trt/casevpr_322_backbone_fp16.engine";
    fs::path encoder_engine = "onnx_model/trt/casevpr_322_encoder_fp32.engine";
    std::string network = "casevpr";
    std::string report_pair = "last";
    fs::path jist_engine = "onnx_model/trt/JIST_r18_512_seqgem_frames_fp16.engine";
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
      ("n-seq", po::value(&n_seq)->default_value(n_seq),
       "spread the CaseNet window over this many retained images (jist_mixvpr_recall_example's frame offsets); "
       "0 = CaseVPR's own consecutive window and streaming back-end")
      ("group-queries", po::bool_switch(),
       "with --n-seq: run CaseNet once per non-overlapping group of n_seq retained images, on the window frames "
       "inside it, and query once per group, as the grouped methods do; default: a window at every frame")
      ("min-time-separation", po::value(&backend_params.min_time_separation)
          ->default_value(backend_params.min_time_separation), "intra: seconds between query and reference")
      ("backbone-engine", po::value(&backbone_engine)->default_value(backbone_engine), "CaseVPR backbone engine")
      ("encoder-engine", po::value(&encoder_engine)->default_value(encoder_engine), "CaseVPR encoder engine")
      ("all-candidates", po::bool_switch(),
       "with --n-seq: write every retrieved candidate of each query (its AdaptSeq-V2 match, tf_value and "
       "score), adding retrieved_image, sequence_similarity and best (1 = the one seq2frame reports)")
      ("report-pair", po::value(&report_pair)->default_value(report_pair),
       "with --n-seq: last (CaseVPR: the path's cell at the query's last frame) or path-best (the path's cell "
       "with the smallest cosine distance, so both ends can move)")
      ("network", po::value(&network)->default_value(network),
       "casevpr, or jist (needs --group-queries): JIST's descriptors in the same per-group back-end")
      ("jist-engine", po::value(&jist_engine)->default_value(jist_engine),
       "--network jist: JIST engine with a frame_descriptors output")
      ("descriptor-cache-dir", po::value(&cache_dir),
       "reuse or store per-dataset descriptors (--n-seq 0) and backbone tokens here")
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
    const bool group_queries = arguments["group-queries"].as<bool>();
    const bool all_candidates = arguments["all-candidates"].as<bool>();
    if (n_skip <= 0 || max_frames < 0) throw std::invalid_argument("--n-skip must be positive, --max-frames >= 0");
    for (const std::string& database : databases) {
      if (database != "inter" && database != "intra") throw std::invalid_argument("Unknown database: " + database);
    }
    if (cache_only && cache_dir.empty()) throw std::invalid_argument("--cache-only needs --descriptor-cache-dir");
    const bool windowed = n_seq != 0;
    if (windowed && n_seq < backend_params.seq_length) {
      throw std::invalid_argument("--n-seq must be 0 or at least the CaseNet window (" +
                                  std::to_string(backend_params.seq_length) + ")");
    }
    if (group_queries && !windowed) throw std::invalid_argument("--group-queries needs --n-seq");
    if (network != "casevpr" && network != "jist") throw std::invalid_argument("Unknown --network: " + network);
    if (network == "jist" && !group_queries) throw std::invalid_argument("--network jist needs --group-queries");
    if (all_candidates && !windowed) throw std::invalid_argument("--all-candidates needs --n-seq");
    if (report_pair != "last" && report_pair != "path-best") {
      throw std::invalid_argument("Unknown --report-pair: " + report_pair);
    }
    if (report_pair != "last" && !windowed) throw std::invalid_argument("--report-pair path-best needs --n-seq");
    const bool path_best = report_pair == "path-best";
    if (windowed && cache_only) {
      throw std::invalid_argument("--cache-only only applies to --n-seq 0; spread windows always run the encoder");
    }
    const std::vector<int> offsets = windowed ? windowOffsets(n_seq, backend_params.seq_length) : std::vector<int>();
    // Python resolves the root, so the detection image paths are identical.
    dataset_root = fs::weakly_canonical(fs::absolute(dataset_root));

    std::vector<std::vector<Frame>> frames;
    std::printf("Frame selection (same rules as jist_mixvpr_recall_example)\n");
    for (const std::string& name : datasets) {
      frames.push_back(selectFrames(dataset_root, name, n_skip, pose_max_dt, skip_unposed_images, max_frames));
      std::printf("  %-12s %6zu frames\n", name.c_str(), frames.back().size());
    }
    if (windowed) {
      std::printf("CaseNet window spread over n_seq=%d retained images, offsets", n_seq);
      for (const int offset : offsets) std::printf(" %d", offset);
      std::printf(group_queries ? "; one CaseNet run and one query per group of n_seq\n"
                                : "; a window and a query at every frame\n");
    }

    // Descriptors of every dataset, from the caches or the engines.
    const std::string tag = modelTag(backbone_engine, encoder_engine);
    const std::string token_tag = "tensorrt " + describeEngine(backbone_engine);
    if (!cache_dir.empty()) fs::create_directories(cache_dir);
    std::unique_ptr<xfeat::JistTRT> jist;
    const auto load_jist = [&]() -> xfeat::JistTRT& {
      if (!jist) {
        xfeat::JistTRT::Params params;
        params.model_path = jist_engine.string();
        jist = std::make_unique<xfeat::JistTRT>(params);
        if (jist->get_seq_length() != backend_params.seq_length || !jist->has_frame_descriptors()) {
          throw std::runtime_error("--network jist needs a " + std::to_string(backend_params.seq_length) +
                                   "-frame JIST engine with frame descriptors");
        }
      }
      return *jist;
    };
    std::unique_ptr<xfeat::CaseVprTRT> model;
    const auto load_model = [&]() -> xfeat::CaseVprTRT& {
      if (!model) {
        xfeat::CaseVprTRT::Params params;
        params.model_path = backbone_engine.string();
        params.encoder_model_path = encoder_engine.string();
        model = std::make_unique<xfeat::CaseVprTRT>(params);
        if (model->get_seq_length() != backend_params.seq_length) {
          throw std::runtime_error("The encoder engine window does not match the back-end seq_length");
        }
      }
      return *model;
    };
    const auto traversal_tokens = [&](size_t d, uint64_t hash) -> std::vector<cv::Mat> {
      const fs::path cache_path = cache_dir.empty() ? fs::path() : cache_dir / (datasets[d] + ".tokens");
      if (!cache_dir.empty()) {
        if (auto cached = readTokenCache(cache_path, hash, frames[d].size(), token_tag)) {
          std::printf("  %s: backbone tokens from %s\n", datasets[d].c_str(), cache_path.string().c_str());
          return std::move(*cached);
        }
      }
      std::printf("  %s: running the backbone on %zu frames\n", datasets[d].c_str(), frames[d].size());
      std::vector<cv::Mat> tokens = extractTraversalTokens(load_model(), frames[d]);
      if (!cache_dir.empty()) writeTokenCache(cache_path, hash, token_tag, tokens);
      return tokens;
    };
    std::vector<DatasetDescriptors> descriptors(datasets.size());
    // Frame of each descriptor row: the selected frames, or encodeGroups()' rows.
    std::vector<std::vector<Frame>> row_frames = frames;
    size_t network_runs = 0;
    const auto encode_start = std::chrono::steady_clock::now();
    for (size_t d = 0; d < datasets.size(); ++d) {
      const uint64_t hash = selectionHash(frames[d]);
      if (group_queries) {
        std::printf("  %s: %s once per group\n", datasets[d].c_str(), network == "jist" ? "JIST" : "CaseNet");
        GroupedTraversal grouped = network == "jist" ? encodeGroups(load_jist(), frames[d], n_seq, offsets)
                                                     : encodeGroups(load_model(), frames[d], n_seq, offsets);
        network_runs += grouped.network_runs;
        descriptors[d] = std::move(grouped.rows);
        row_frames[d] = std::move(grouped.frames);
        continue;
      }
      if (windowed) {
        const std::vector<cv::Mat> tokens = traversal_tokens(d, hash);
        descriptors[d] = encodeWindows(load_model(), tokens, offsets);
        continue;
      }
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
      const std::vector<cv::Mat> tokens = traversal_tokens(d, hash);
      std::printf("  %s: encoding %zu frames\n", datasets[d].c_str(), frames[d].size());
      descriptors[d] = encodeTraversal(load_model(), tokens);
      if (!cache_dir.empty()) writeCache(cache_path, hash, tag, descriptors[d]);
    }
    model.reset();  // release GPU memory
    jist.reset();
    std::printf("Descriptors ready (%.0f s)\n", secondsSince(encode_start));
    if (group_queries) {
      size_t frame_count = 0;
      for (const auto& traversal : frames) frame_count += traversal.size();
      std::printf("%s runs: %zu for %zu retained frames (one per %d)\n",
                  network == "jist" ? "JIST" : "CaseNet",
                  network_runs,
                  frame_count,
                  n_seq);
    }

    std::vector<Detection> detections;
    const auto match_start = std::chrono::steady_clock::now();
    xfeat::CaseVprBackend backend(backend_params);
    const auto has = [&](const char* database) {
      return std::find(databases.begin(), databases.end(), database) != databases.end();
    };
    if (windowed) {
      // Group queries search encodeGroups()' rows, whose windows are consecutive rows.
      const WindowedSeq2Frame matcher(backend_params,
                                      group_queries ? windowOffsets(backend_params.ds, backend_params.ds) : offsets);
      if (has("inter")) {
        for (size_t r = 0; r < datasets.size(); ++r) {
          for (size_t q = r + 1; q < datasets.size(); ++q) {
            const auto start = std::chrono::steady_clock::now();
            const std::vector<WindowMatch> matches = matcher.searchReference(descriptors[r], descriptors[q]);
            size_t reported = 0;
            for (const WindowMatch& match : matches) {
              reported += match.best;
              if (!match.best && !all_candidates) continue;
              const auto [reference_row, query_row] = reportedPair(match, path_best, [](int, int) { return true; });
              Detection detection{"inter",
                                  datasets[r],
                                  datasets[q],
                                  row_frames[r][reference_row].image,
                                  row_frames[q][query_row].image,
                                  match.tf_value,
                                  matcher.score(match.tf_value)};
              detection.retrieved_image = row_frames[r][match.retrieved_index].image;
              detection.sequence_similarity = match.sequence_similarity;
              detection.best = match.best;
              detections.push_back(std::move(detection));
            }
            std::printf("[inter] reference %s <- query %s: %zu matches (%.1f s)\n",
                        datasets[r].c_str(),
                        datasets[q].c_str(),
                        reported,
                        secondsSince(start));
            std::fflush(stdout);
          }
        }
      }
      if (has("intra")) {
        for (size_t d = 0; d < datasets.size(); ++d) {
          const auto start = std::chrono::steady_clock::now();
          std::vector<double> timestamps;
          for (const Frame& frame : row_frames[d]) timestamps.push_back(frame.timestamp);
          const std::vector<WindowMatch> matches = matcher.searchOnline(descriptors[d], timestamps);
          size_t reported = 0;
          for (const WindowMatch& match : matches) {
            reported += match.best;
            if (!match.best && !all_candidates) continue;
            // A pair before the query's last frame must still respect the exclusion.
            const auto [reference_row, query_row] = reportedPair(match, path_best, [&](int row, int column) {
              return row_frames[d][column].timestamp - row_frames[d][row].timestamp >=
                     backend_params.min_time_separation;
            });
            const Frame& reference = row_frames[d][reference_row];
            const Frame& query = row_frames[d][query_row];
            if (query.timestamp - reference.timestamp < backend_params.min_time_separation) {
              throw std::logic_error("Online CaseVPR search returned a match inside the exclusion window");
            }
            Detection detection{"intra",
                                datasets[d],
                                datasets[d],
                                reference.image,
                                query.image,
                                match.tf_value,
                                matcher.score(match.tf_value)};
            detection.retrieved_image = row_frames[d][match.retrieved_index].image;
            detection.sequence_similarity = match.sequence_similarity;
            detection.best = match.best;
            detections.push_back(std::move(detection));
          }
          std::printf("[intra] online loop over %s: %zu matches (%.1f s)\n",
                      datasets[d].c_str(),
                      reported,
                      secondsSince(start));
          std::fflush(stdout);
        }
      }
    }
    if (!windowed && has("inter")) {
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
    if (!windowed && has("intra")) {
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
    writeDetections(output, detections, all_candidates);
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
