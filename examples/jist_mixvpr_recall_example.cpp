#include <algorithm>
#include <array>
#include <boost/program_options.hpp>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "xfeat-cpp/lighterglue_trt.h"
#include "xfeat-cpp/place_recognition/casevpr_trt.h"
#include "xfeat-cpp/place_recognition/jist_trt.h"
#include "xfeat-cpp/place_recognition/mixvpr_trt.h"
#include "xfeat-cpp/place_recognition/salad_trt.h"
#include "xfeat-cpp/xfeat_trt.h"

namespace fs = std::filesystem;
namespace po = boost::program_options;

namespace {

struct Vec3 {
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
};

struct Pose {
  double timestamp = 0.0;
  Vec3 translation;
  double yaw = 0.0;
};

struct Dataset {
  std::string name;
  fs::path image_dir;
  fs::path pose_path;
  std::vector<Pose> poses;
};

struct Sequence {
  size_t dataset_index = 0;
  std::vector<fs::path> images;
  std::vector<double> frame_timestamps;
  std::vector<Pose> frame_poses;
  std::vector<double> frame_pose_dts;
  size_t first_source_index = 0;
  size_t last_source_index = 0;
  double timestamp = 0.0;
  Pose pose;
  double pose_dt = 0.0;
};

struct GroundTruthReference {
  size_t dataset = 0;
  double timestamp = 0.0;
  double distance = 0.0;
  double yaw_difference = 0.0;
};

struct GroundTruthLoop {
  size_t query_dataset = 0;
  double query_timestamp = 0.0;
  std::vector<GroundTruthReference> references;
};

struct Detection {
  size_t first_dataset = 0;
  size_t second_dataset = 0;
  double first_time = 0.0;
  double second_time = 0.0;
  double retrieval_score = 0.0;
  bool selected_frame_positive = false;
  const fs::path* first_image = nullptr;
  const fs::path* second_image = nullptr;
  // Last images of the two retrieved groups (unset for external detections).
  const fs::path* first_group_image = nullptr;
  const fs::path* second_group_image = nullptr;
  // Indices of the two retrieved groups (unset for external detections).
  size_t first_sequence = std::numeric_limits<size_t>::max();
  size_t second_sequence = std::numeric_limits<size_t>::max();
};

enum class EvaluationMode {
  kLastFrame,
  kTemporalAny,
};

enum class EvaluationScope {
  kAll,
  kIntraDataset,
  kInterDataset,
};

struct FramePair {
  size_t first = 0;
  size_t second = 0;
};

struct RetrievalResult {
  uint64_t candidate_pairs = 0;
  std::vector<Detection> detections;
};

struct VerificationParams {
  int xfeat_top_k = 500;
  int minimum_matches = 20;
  int minimum_inliers = 15;
  double minimum_inlier_ratio = 0.25;
  double ransac_reprojection_threshold = 2.0;
  double ransac_confidence = 0.999;
  int ransac_max_iterations = 2000;
};

struct VerificationStats {
  uint64_t requested_pairs = 0;
  uint64_t accepted_requests = 0;
  uint64_t unique_pairs = 0;
  uint64_t pair_cache_hits = 0;
  uint64_t feature_extractions = 0;
  double feature_extraction_ms = 0.0;
  double lighterglue_ms = 0.0;
  double ransac_ms = 0.0;
};

struct Metrics {
  uint64_t candidate_pairs = 0;
  uint64_t ground_truth_loops = 0;
  uint64_t predicted_positives = 0;
  uint64_t detected_ground_truth_loops = 0;
  uint64_t correct_predicted_positives = 0;
  uint64_t false_positives = 0;
  uint64_t false_negatives = 0;
};

struct MetricRates {
  double recall = std::numeric_limits<double>::quiet_NaN();
  double precision = std::numeric_limits<double>::quiet_NaN();
  double f1 = std::numeric_limits<double>::quiet_NaN();
};

bool isImagePath(const fs::path& path) {
  std::string extension = path.extension().string();
  std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return extension == ".png" || extension == ".jpg" || extension == ".jpeg" || extension == ".bmp" ||
         extension == ".tif" || extension == ".tiff";
}

std::vector<fs::path> listImages(const fs::path& image_dir) {
  if (!fs::is_directory(image_dir)) {
    throw std::runtime_error("Image directory does not exist: " + image_dir.string());
  }

  std::vector<fs::path> images;
  for (const auto& entry : fs::directory_iterator(image_dir)) {
    if (entry.is_regular_file() && isImagePath(entry.path())) {
      images.push_back(entry.path());
    }
  }
  std::sort(images.begin(), images.end());
  if (images.empty()) {
    throw std::runtime_error("No images found in: " + image_dir.string());
  }
  return images;
}

double imageTimestampSeconds(const fs::path& image_path) {
  const std::string stem = image_path.stem().string();
  const long double value = std::stold(stem);
  if (value > 1.0e12L) {
    return static_cast<double>(value * 1.0e-9L);
  }
  return static_cast<double>(value);
}

std::vector<Pose> readPoses(const fs::path& pose_path) {
  std::ifstream input(pose_path);
  if (!input) {
    throw std::runtime_error("Failed to open pose file: " + pose_path.string());
  }

  std::vector<Pose> poses;
  std::string line;
  while (std::getline(input, line)) {
    if (line.empty() || line.front() == '#') {
      continue;
    }

    std::istringstream row(line);
    Pose pose;
    double qx = 0.0;
    double qy = 0.0;
    double qz = 0.0;
    double qw = 1.0;
    if (row >> pose.timestamp >> pose.translation.x >> pose.translation.y >> pose.translation.z >> qx >> qy >> qz >>
        qw) {
      pose.yaw = std::atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz));
      poses.push_back(pose);
    }
  }

  if (poses.empty()) {
    throw std::runtime_error("Pose file has no valid rows: " + pose_path.string());
  }
  std::sort(poses.begin(), poses.end(), [](const Pose& lhs, const Pose& rhs) { return lhs.timestamp < rhs.timestamp; });
  return poses;
}

Pose nearestPose(const std::vector<Pose>& poses, double timestamp, double max_dt, double* dt_out) {
  const auto next = std::lower_bound(
      poses.begin(), poses.end(), timestamp, [](const Pose& pose, double value) { return pose.timestamp < value; });

  const Pose* best = next == poses.end() ? nullptr : &*next;
  if (next != poses.begin()) {
    const Pose* previous = &*(next - 1);
    if (best == nullptr || std::abs(previous->timestamp - timestamp) < std::abs(best->timestamp - timestamp)) {
      best = previous;
    }
  }
  if (best == nullptr) {
    throw std::runtime_error("No pose available for timestamp " + std::to_string(timestamp));
  }

  const double dt = best->timestamp - timestamp;
  if (std::abs(dt) > max_dt) {
    throw std::runtime_error("Nearest pose is " + std::to_string(dt) + " seconds from image timestamp " +
                             std::to_string(timestamp) + ", exceeding --pose-max-dt");
  }
  if (dt_out != nullptr) {
    *dt_out = dt;
  }
  return *best;
}

double translationDistance(const Pose& lhs, const Pose& rhs) {
  const double dx = lhs.translation.x - rhs.translation.x;
  const double dy = lhs.translation.y - rhs.translation.y;
  const double dz = lhs.translation.z - rhs.translation.z;
  return std::sqrt(dx * dx + dy * dy + dz * dz);
}

double yawDifference(const Pose& lhs, const Pose& rhs) {
  return std::abs(std::remainder(lhs.yaw - rhs.yaw, 2.0 * std::acos(-1.0)));
}

std::vector<Pose> sampleTrajectory(const std::vector<Pose>& poses, double sample_period) {
  std::vector<Pose> samples;
  for (double timestamp = poses.front().timestamp; timestamp <= poses.back().timestamp; timestamp += sample_period) {
    samples.push_back(nearestPose(poses, timestamp, std::numeric_limits<double>::infinity(), nullptr));
  }
  if (poses.back().timestamp - samples.back().timestamp > 0.5 * sample_period) {
    samples.push_back(poses.back());
  }
  return samples;
}

std::vector<GroundTruthLoop> extractGroundTruthLoops(const std::vector<std::vector<Pose>>& trajectories,
                                                     double positive_distance,
                                                     double positive_yaw_difference,
                                                     double min_time_separation) {
  std::vector<GroundTruthLoop> loops;
  for (size_t query_dataset = 0; query_dataset < trajectories.size(); ++query_dataset) {
    for (const Pose& query_pose : trajectories[query_dataset]) {
      GroundTruthLoop loop;
      loop.query_dataset = query_dataset;
      loop.query_timestamp = query_pose.timestamp;
      for (size_t reference_dataset = 0; reference_dataset <= query_dataset; ++reference_dataset) {
        for (const Pose& reference_pose : trajectories[reference_dataset]) {
          if (reference_dataset == query_dataset) {
            if (reference_pose.timestamp >= query_pose.timestamp) {
              break;
            }
            if (query_pose.timestamp - reference_pose.timestamp < min_time_separation) {
              continue;
            }
          }
          const double distance = translationDistance(reference_pose, query_pose);
          const double yaw_difference = yawDifference(reference_pose, query_pose);
          if (distance <= positive_distance && yaw_difference <= positive_yaw_difference) {
            loop.references.push_back({reference_dataset, reference_pose.timestamp, distance, yaw_difference});
          }
        }
      }
      if (!loop.references.empty()) {
        loops.push_back(std::move(loop));
      }
    }
  }
  return loops;
}

std::vector<Sequence> makeSequences(const std::vector<fs::path>& all_images,
                                    const std::vector<Pose>& poses,
                                    size_t dataset_index,
                                    size_t n_skip,
                                    size_t n_seq,
                                    size_t max_sequences,
                                    double pose_max_dt,
                                    bool skip_unposed_images,
                                    size_t* skipped_images) {
  std::vector<size_t> pose_aligned_indices;
  pose_aligned_indices.reserve(all_images.size());
  for (size_t index = 0; index < all_images.size(); ++index) {
    if (skip_unposed_images) {
      double pose_dt = 0.0;
      nearestPose(poses, imageTimestampSeconds(all_images[index]), std::numeric_limits<double>::infinity(), &pose_dt);
      if (std::abs(pose_dt) > pose_max_dt) {
        if (skipped_images != nullptr) {
          ++*skipped_images;
        }
        continue;
      }
    }
    pose_aligned_indices.push_back(index);
  }

  std::vector<size_t> sampled_indices;
  sampled_indices.reserve((pose_aligned_indices.size() + n_skip - 1) / n_skip);
  for (size_t index = 0; index < pose_aligned_indices.size(); index += n_skip) {
    sampled_indices.push_back(pose_aligned_indices[index]);
  }

  size_t sequence_count = sampled_indices.size() / n_seq;
  if (max_sequences > 0) {
    sequence_count = std::min(sequence_count, max_sequences);
  }

  std::vector<Sequence> sequences;
  sequences.reserve(sequence_count);
  for (size_t sequence_index = 0; sequence_index < sequence_count; ++sequence_index) {
    const size_t sampled_start = sequence_index * n_seq;
    Sequence sequence;
    sequence.dataset_index = dataset_index;
    sequence.images.reserve(n_seq);
    sequence.frame_timestamps.reserve(n_seq);
    sequence.frame_poses.reserve(n_seq);
    sequence.frame_pose_dts.reserve(n_seq);
    for (size_t offset = 0; offset < n_seq; ++offset) {
      const fs::path& image_path = all_images[sampled_indices[sampled_start + offset]];
      const double timestamp = imageTimestampSeconds(image_path);
      double pose_dt = 0.0;
      sequence.images.push_back(image_path);
      sequence.frame_timestamps.push_back(timestamp);
      sequence.frame_poses.push_back(nearestPose(poses, timestamp, pose_max_dt, &pose_dt));
      sequence.frame_pose_dts.push_back(pose_dt);
    }

    sequence.first_source_index = sampled_indices[sampled_start];
    sequence.last_source_index = sampled_indices[sampled_start + n_seq - 1];
    sequence.timestamp = sequence.frame_timestamps.back();
    sequence.pose = sequence.frame_poses.back();
    sequence.pose_dt = sequence.frame_pose_dts.back();
    sequences.push_back(std::move(sequence));
  }
  return sequences;
}

std::vector<size_t> jistFrameOffsets(size_t logical_group_size, size_t jist_input_frames) {
  if (logical_group_size < jist_input_frames || jist_input_frames == 0) {
    throw std::invalid_argument("Logical sequence must contain at least as many images as the JIST engine input");
  }

  std::vector<size_t> offsets;
  offsets.reserve(jist_input_frames);
  for (size_t frame = 0; frame < jist_input_frames; ++frame) {
    offsets.push_back(jist_input_frames == 1
                          ? logical_group_size - 1
                          : static_cast<size_t>(std::llround(static_cast<double>(frame) * (logical_group_size - 1) /
                                                             static_cast<double>(jist_input_frames - 1))));
  }
  return offsets;
}

std::vector<cv::Mat> loadJistImages(const Sequence& sequence, size_t jist_input_frames) {
  std::vector<cv::Mat> images;
  images.reserve(jist_input_frames);
  for (const size_t group_offset : jistFrameOffsets(sequence.images.size(), jist_input_frames)) {
    const fs::path& path = sequence.images[group_offset];
    cv::Mat image = cv::imread(path.string(), cv::IMREAD_COLOR);
    if (image.empty()) {
      throw std::runtime_error("Failed to read image: " + path.string());
    }
    images.push_back(std::move(image));
  }
  return images;
}

bool detectionMatchesLoop(const Detection& detection, const GroundTruthLoop& loop, double tolerance) {
  if (detection.second_dataset != loop.query_dataset ||
      std::abs(detection.second_time - loop.query_timestamp) > tolerance) {
    return false;
  }
  return std::any_of(loop.references.begin(), loop.references.end(), [&](const GroundTruthReference& reference) {
    return detection.first_dataset == reference.dataset &&
           std::abs(detection.first_time - reference.timestamp) <= tolerance;
  });
}

Metrics evaluateDetections(const std::vector<Detection>& detections,
                           uint64_t candidate_pairs,
                           const std::vector<GroundTruthLoop>& ground_truth_loops,
                           double gt_sample_period,
                           double temporal_match_tolerance,
                           EvaluationMode mode) {
  Metrics metrics;
  metrics.candidate_pairs = candidate_pairs;
  metrics.ground_truth_loops = ground_truth_loops.size();
  metrics.predicted_positives = detections.size();

  const double selected_frame_assignment_tolerance = gt_sample_period;
  const double recall_tolerance =
      mode == EvaluationMode::kTemporalAny ? temporal_match_tolerance : selected_frame_assignment_tolerance;
  const auto dataset_pair_key = [](size_t first_dataset, size_t second_dataset) {
    return (static_cast<uint64_t>(first_dataset) << 32U) | static_cast<uint64_t>(second_dataset);
  };
  std::unordered_map<uint64_t, std::vector<const Detection*>> detections_by_dataset_pair;
  for (const Detection& detection : detections) {
    if (mode == EvaluationMode::kTemporalAny || detection.selected_frame_positive) {
      detections_by_dataset_pair[dataset_pair_key(detection.first_dataset, detection.second_dataset)].push_back(
          &detection);
    }
  }
  for (auto& [_, pair_detections] : detections_by_dataset_pair) {
    std::sort(pair_detections.begin(), pair_detections.end(), [](const Detection* lhs, const Detection* rhs) {
      return lhs->second_time < rhs->second_time;
    });
  }

  for (const GroundTruthLoop& loop : ground_truth_loops) {
    const bool detected = std::any_of(loop.references.begin(), loop.references.end(), [&](const auto& reference) {
      const auto found = detections_by_dataset_pair.find(dataset_pair_key(reference.dataset, loop.query_dataset));
      if (found == detections_by_dataset_pair.end()) {
        return false;
      }
      const auto& pair_detections = found->second;
      auto detection = std::lower_bound(
          pair_detections.begin(),
          pair_detections.end(),
          loop.query_timestamp - recall_tolerance,
          [](const Detection* candidate, double timestamp) { return candidate->second_time < timestamp; });
      for (; detection != pair_detections.end() && (*detection)->second_time <= loop.query_timestamp + recall_tolerance;
           ++detection) {
        if (std::abs((*detection)->first_time - reference.timestamp) <= recall_tolerance) {
          return true;
        }
      }
      return false;
    });
    metrics.detected_ground_truth_loops += detected;
  }

  for (const Detection& detection : detections) {
    bool correct = detection.selected_frame_positive;
    if (!correct && mode == EvaluationMode::kTemporalAny) {
      correct = std::any_of(ground_truth_loops.begin(), ground_truth_loops.end(), [&](const GroundTruthLoop& loop) {
        return detectionMatchesLoop(detection, loop, temporal_match_tolerance);
      });
    }
    metrics.correct_predicted_positives += correct;
  }
  metrics.false_positives = metrics.predicted_positives - metrics.correct_predicted_positives;
  metrics.false_negatives = metrics.ground_truth_loops - metrics.detected_ground_truth_loops;
  return metrics;
}

RetrievalResult retrieveMethod(const cv::Mat& descriptors,
                               const std::vector<Sequence>& sequences,
                               double threshold,
                               double positive_distance,
                               double positive_yaw_difference,
                               double min_time_separation) {
  if (descriptors.rows != static_cast<int>(sequences.size())) {
    throw std::invalid_argument("Descriptor and sequence counts do not match");
  }

  RetrievalResult result;
  for (int first = 0; first < descriptors.rows; ++first) {
    for (int second = first + 1; second < descriptors.rows; ++second) {
      const Sequence& first_sequence = sequences[static_cast<size_t>(first)];
      const Sequence& second_sequence = sequences[static_cast<size_t>(second)];
      if (first_sequence.dataset_index == second_sequence.dataset_index &&
          second_sequence.timestamp - first_sequence.timestamp < min_time_separation) {
        continue;
      }

      ++result.candidate_pairs;
      const double retrieval_score = descriptors.row(first).dot(descriptors.row(second));
      if (retrieval_score < threshold) {
        continue;
      }

      Detection detection;
      detection.first_dataset = first_sequence.dataset_index;
      detection.second_dataset = second_sequence.dataset_index;
      detection.first_time = first_sequence.timestamp;
      detection.second_time = second_sequence.timestamp;
      detection.retrieval_score = retrieval_score;
      detection.selected_frame_positive =
          translationDistance(first_sequence.pose, second_sequence.pose) <= positive_distance &&
          yawDifference(first_sequence.pose, second_sequence.pose) <= positive_yaw_difference;
      detection.first_image = &first_sequence.images.back();
      detection.second_image = &second_sequence.images.back();
      detection.first_group_image = &first_sequence.images.back();
      detection.second_group_image = &second_sequence.images.back();
      detection.first_sequence = static_cast<size_t>(first);
      detection.second_sequence = static_cast<size_t>(second);
      result.detections.push_back(std::move(detection));
    }
  }
  return result;
}

// Which detections become verification candidates in the PR sweep.
struct CandidateRule {
  bool best_match_per_robot = false;
  // --pr-causal: when each group becomes available, in seconds since its robot's
  // first image (indexed like the sequences); empty otherwise.
  std::vector<double> arrival;
};

// The SLAM loop-closure module's candidate rule (--pr-best-match-per-robot):
// each group is a query that every robot searches in its own database, and
// only the best match there becomes a candidate, if it reaches the threshold.
// The later group of a same-robot pair queries the earlier one. A pair that is
// the best match in both directions is verified twice, once by each robot, so
// it is kept twice. Every detection reaches the lowest PR threshold, so the
// best detection of a query and robot is its best match whenever any match
// reaches that threshold, and the rule holds at every threshold of the sweep.
//
// With --pr-causal (rule.arrival set), a query searches only the groups that
// arrived before it, as in SB-SLAM, where the robots' bags start together and
// each keyframe is searched once, against what the other robots have sent so
// far: an inter-robot pair is then compared once, by its later group.
RetrievalResult keepBestMatchPerRobot(RetrievalResult retrieval, const CandidateRule& rule) {
  if (!rule.best_match_per_robot) {
    return retrieval;
  }
  const bool causal = !rule.arrival.empty();
  std::unordered_map<uint64_t, size_t> best;  // (query group, database robot) -> detection
  const auto consider = [&](size_t query, size_t robot, size_t index) {
    const uint64_t key = (static_cast<uint64_t>(query) << 16) | static_cast<uint64_t>(robot);
    const auto [found, inserted] = best.emplace(key, index);
    if (!inserted &&
        retrieval.detections[index].retrieval_score > retrieval.detections[found->second].retrieval_score) {
      found->second = index;
    }
  };
  for (size_t index = 0; index < retrieval.detections.size(); ++index) {
    const Detection& detection = retrieval.detections[index];
    if (detection.first_sequence == std::numeric_limits<size_t>::max() || detection.first_dataset >= (1u << 16)) {
      throw std::logic_error("--pr-best-match-per-robot needs detections with their groups");
    }
    if (detection.first_dataset == detection.second_dataset) {
      consider(detection.second_sequence, detection.first_dataset, index);
      continue;
    }
    if (causal && (detection.first_sequence >= rule.arrival.size() || detection.second_sequence >= rule.arrival.size())) {
      throw std::logic_error("--pr-causal: detection group without an arrival time");
    }
    const bool second_later =
        !causal || rule.arrival[detection.second_sequence] >= rule.arrival[detection.first_sequence];
    const bool first_later =
        !causal || rule.arrival[detection.first_sequence] > rule.arrival[detection.second_sequence];
    if (second_later) {
      consider(detection.second_sequence, detection.first_dataset, index);
    }
    if (first_later) {
      consider(detection.first_sequence, detection.second_dataset, index);
    }
  }
  std::vector<size_t> kept;
  kept.reserve(best.size());
  for (const auto& entry : best) {
    kept.push_back(entry.second);
  }
  std::sort(kept.begin(), kept.end());
  RetrievalResult result;
  result.candidate_pairs = retrieval.candidate_pairs;
  result.detections.reserve(kept.size());
  for (const size_t index : kept) {
    result.detections.push_back(retrieval.detections[index]);
  }
  return result;
}

FramePair selectArgmaxFramePair(const std::vector<double>& similarities, size_t frame_count) {
  const auto best = std::max_element(similarities.begin(), similarities.end());
  const size_t flat_index = static_cast<size_t>(std::distance(similarities.begin(), best));
  return {flat_index / frame_count, flat_index % frame_count};
}

// Same-robot pairs: rule out the image pairs closer in time than the same-run
// exclusion, so that the argmax never reports a pair the ground truth excludes.
// The pair of last frames always remains, because the sequences themselves passed
// the exclusion. similarities[i * T + j] pairs image offsets[i] of `first` with
// image offsets[j] of `second`.
void excludeSameRunFramePairs(std::vector<double>& similarities,
                              const Sequence& first,
                              const Sequence& second,
                              const std::vector<size_t>& offsets,
                              double min_time_separation) {
  if (first.dataset_index != second.dataset_index) {
    return;
  }
  const size_t frame_count = offsets.size();
  for (size_t i = 0; i < frame_count; ++i) {
    for (size_t j = 0; j < frame_count; ++j) {
      if (std::abs(second.frame_timestamps[offsets[j]] - first.frame_timestamps[offsets[i]]) < min_time_separation) {
        similarities[i * frame_count + j] = -std::numeric_limits<double>::infinity();
      }
    }
  }
}

// One refined JIST match: the image reported in each sequence, given as the
// index of the sequence that holds it and its offset in that sequence's images.
struct RefinedFramePair {
  size_t first_sequence = 0;
  size_t first_offset = 0;
  size_t second_sequence = 0;
  size_t second_offset = 0;
};

void validateJistDescriptors(const cv::Mat& sequence_descriptors,
                             const cv::Mat& frame_descriptors,
                             const std::vector<Sequence>& sequences,
                             size_t jist_input_frames) {
  if (sequence_descriptors.rows != static_cast<int>(sequences.size()) ||
      frame_descriptors.rows != static_cast<int>(sequences.size() * jist_input_frames) ||
      frame_descriptors.cols != sequence_descriptors.cols) {
    throw std::invalid_argument("JIST sequence/frame descriptors are invalid");
  }
}

// Pair loop shared by the JIST refinements. Retrieval and its threshold use
// the sequence score only; select_frames(first, second) chooses which image
// pair represents an accepted match, so every refinement has the same
// detection count at a given threshold.
template <typename SelectFrames>
RetrievalResult retrieveRefinedJist(const cv::Mat& sequence_descriptors,
                                    const std::vector<Sequence>& sequences,
                                    double threshold,
                                    double positive_distance,
                                    double positive_yaw_difference,
                                    double min_time_separation,
                                    const SelectFrames& select_frames) {
  RetrievalResult result;
  for (int first = 0; first < sequence_descriptors.rows; ++first) {
    for (int second = first + 1; second < sequence_descriptors.rows; ++second) {
      const Sequence& first_sequence = sequences[static_cast<size_t>(first)];
      const Sequence& second_sequence = sequences[static_cast<size_t>(second)];
      if (first_sequence.dataset_index == second_sequence.dataset_index &&
          second_sequence.timestamp - first_sequence.timestamp < min_time_separation) {
        continue;
      }

      ++result.candidate_pairs;
      const double retrieval_score = sequence_descriptors.row(first).dot(sequence_descriptors.row(second));
      if (retrieval_score < threshold) {
        continue;
      }

      const RefinedFramePair selected = select_frames(static_cast<size_t>(first), static_cast<size_t>(second));
      const Sequence& first_selected = sequences[selected.first_sequence];
      const Sequence& second_selected = sequences[selected.second_sequence];
      const Pose& first_pose = first_selected.frame_poses[selected.first_offset];
      const Pose& second_pose = second_selected.frame_poses[selected.second_offset];
      Detection detection;
      detection.first_dataset = first_selected.dataset_index;
      detection.second_dataset = second_selected.dataset_index;
      detection.first_time = first_selected.frame_timestamps[selected.first_offset];
      detection.second_time = second_selected.frame_timestamps[selected.second_offset];
      detection.retrieval_score = retrieval_score;
      const bool selected_pair_is_temporally_eligible =
          detection.first_dataset != detection.second_dataset ||
          detection.second_time - detection.first_time >= min_time_separation;
      detection.selected_frame_positive = selected_pair_is_temporally_eligible &&
                                          translationDistance(first_pose, second_pose) <= positive_distance &&
                                          yawDifference(first_pose, second_pose) <= positive_yaw_difference;
      detection.first_image = &first_selected.images[selected.first_offset];
      detection.second_image = &second_selected.images[selected.second_offset];
      detection.first_group_image = &first_sequence.images.back();
      detection.second_group_image = &second_sequence.images.back();
      detection.first_sequence = static_cast<size_t>(first);
      detection.second_sequence = static_cast<size_t>(second);
      result.detections.push_back(std::move(detection));
    }
  }
  return result;
}

RetrievalResult retrieveFrameRefinedJist(const cv::Mat& sequence_descriptors,
                                         const cv::Mat& frame_descriptors,
                                         const std::vector<Sequence>& sequences,
                                         size_t jist_input_frames,
                                         double threshold,
                                         double positive_distance,
                                         double positive_yaw_difference,
                                         double min_time_separation) {
  validateJistDescriptors(sequence_descriptors, frame_descriptors, sequences, jist_input_frames);
  const std::vector<size_t> frame_offsets = jistFrameOffsets(sequences.front().images.size(), jist_input_frames);
  const auto select_argmax = [&](size_t first, size_t second) {
    std::vector<double> similarities(jist_input_frames * jist_input_frames);
    for (size_t first_frame = 0; first_frame < jist_input_frames; ++first_frame) {
      const int first_row = static_cast<int>(first * jist_input_frames + first_frame);
      for (size_t second_frame = 0; second_frame < jist_input_frames; ++second_frame) {
        const int second_row = static_cast<int>(second * jist_input_frames + second_frame);
        similarities[first_frame * jist_input_frames + second_frame] =
            frame_descriptors.row(first_row).dot(frame_descriptors.row(second_row));
      }
    }
    excludeSameRunFramePairs(similarities, sequences[first], sequences[second], frame_offsets, min_time_separation);
    const FramePair selected = selectArgmaxFramePair(similarities, jist_input_frames);
    return RefinedFramePair{first, frame_offsets[selected.first], second, frame_offsets[selected.second]};
  };
  return retrieveRefinedJist(sequence_descriptors,
                             sequences,
                             threshold,
                             positive_distance,
                             positive_yaw_difference,
                             min_time_separation,
                             select_argmax);
}

// JIST refinement with CaseVPR's AdaptSeq-V2 sequence-to-frame matcher
// (thirdparty/CaseVPR/src/casevpr/backend.py, __seq_desc_adaptseq_v2).
//
// The later sequence of a pair is the query; its T JIST frames are the
// columns. The rows are the JIST frames of the earlier sequence's whole
// dataset in time order, so the alignment can continue into neighbouring
// groups. With D = 1 - cosine similarity of the frame descriptors:
//   1. start at the minimum of D over the retrieved group's T rows and all T
//      columns (first minimum in row-major order; this is the frame-argmax
//      pair);
//   2. walk to later columns: at column j + 1 take the row with minimum D in
//      [aligned(j), aligned(j) + KK - 1];
//   3. report the query's last frame and the reference frame aligned to it, as
//      CaseVPR reports the matched database frame for the current frame.
// Rows are clipped to the reference dataset and, for same-dataset pairs, to
// frames at least min_time_separation older than the query's last frame, as
// in CaseVPR's online mode with a temporal exclusion.
//
// CaseVPR also walks backwards from the start and sums D along the whole path
// to re-rank its top-K sequence candidates and to threshold. Here every pair
// above the sequence-score threshold is a detection, so that path score is
// unused, and the backward walk, which cannot change the last column, is
// skipped.
RetrievalResult retrieveAdaptSeqRefinedJist(const cv::Mat& sequence_descriptors,
                                            const cv::Mat& frame_descriptors,
                                            const std::vector<Sequence>& sequences,
                                            size_t jist_input_frames,
                                            size_t neighbor_window,
                                            double threshold,
                                            double positive_distance,
                                            double positive_yaw_difference,
                                            double min_time_separation) {
  validateJistDescriptors(sequence_descriptors, frame_descriptors, sequences, jist_input_frames);
  if (neighbor_window == 0) {
    throw std::invalid_argument("The AdaptSeq-V2 neighbour window must be positive");
  }
  const std::vector<size_t> frame_offsets = jistFrameOffsets(sequences.front().images.size(), jist_input_frames);

  // Frame-descriptor rows of each dataset: its sequences are contiguous and
  // time-ordered, so row r of dataset d is frame r % T of sequence
  // first_sequence + r / T.
  struct DatasetRows {
    size_t first_sequence = 0;
    std::vector<double> timestamps;
  };
  std::vector<DatasetRows> dataset_rows;
  for (size_t index = 0; index < sequences.size(); ++index) {
    const Sequence& sequence = sequences[index];
    if (sequence.dataset_index >= dataset_rows.size()) {
      dataset_rows.resize(sequence.dataset_index + 1);
    }
    DatasetRows& rows = dataset_rows[sequence.dataset_index];
    if (rows.timestamps.empty()) {
      rows.first_sequence = index;
    } else if (rows.first_sequence + rows.timestamps.size() / jist_input_frames != index) {
      throw std::logic_error("AdaptSeq-V2 needs each dataset's sequences to be contiguous");
    }
    for (const size_t offset : frame_offsets) {
      const double timestamp = sequence.frame_timestamps[offset];
      if (!rows.timestamps.empty() && timestamp < rows.timestamps.back()) {
        throw std::logic_error("AdaptSeq-V2 needs each dataset's JIST frames in time order");
      }
      rows.timestamps.push_back(timestamp);
    }
  }

  const auto select_adaptseq = [&](size_t first, size_t second) {
    const Sequence& reference = sequences[first];
    const Sequence& query = sequences[second];
    const DatasetRows& rows = dataset_rows[reference.dataset_index];
    size_t row_limit = rows.timestamps.size();
    if (reference.dataset_index == query.dataset_index) {
      // Same comparison as the pair filter, so the retrieved group is
      // always inside the limit.
      const auto old_enough = [&](double timestamp) { return query.timestamp - timestamp >= min_time_separation; };
      row_limit = static_cast<size_t>(std::partition_point(rows.timestamps.begin(), rows.timestamps.end(), old_enough) -
                                      rows.timestamps.begin());
    }
    const size_t block_begin = (first - rows.first_sequence) * jist_input_frames;
    if (block_begin + jist_input_frames > row_limit) {
      throw std::logic_error("Retrieved JIST group lies outside the AdaptSeq-V2 search range");
    }

    const int first_dataset_row = static_cast<int>(rows.first_sequence * jist_input_frames);
    const int first_query_row = static_cast<int>(second * jist_input_frames);
    const auto distance = [&](size_t row, size_t column) {
      return 1.0 - frame_descriptors.row(first_dataset_row + static_cast<int>(row))
                       .dot(frame_descriptors.row(first_query_row + static_cast<int>(column)));
    };

    size_t aligned_row = block_begin;
    size_t start_column = 0;
    double start_distance = std::numeric_limits<double>::infinity();
    for (size_t row = block_begin; row < block_begin + jist_input_frames; ++row) {
      for (size_t column = 0; column < jist_input_frames; ++column) {
        const double value = distance(row, column);
        if (value < start_distance) {
          start_distance = value;
          aligned_row = row;
          start_column = column;
        }
      }
    }

    for (size_t column = start_column + 1; column < jist_input_frames; ++column) {
      const size_t window_end = std::min(aligned_row + neighbor_window, row_limit);
      size_t best_row = aligned_row;
      double best_distance = distance(aligned_row, column);
      for (size_t row = aligned_row + 1; row < window_end; ++row) {
        const double value = distance(row, column);
        if (value < best_distance) {
          best_distance = value;
          best_row = row;
        }
      }
      aligned_row = best_row;
    }

    return RefinedFramePair{rows.first_sequence + aligned_row / jist_input_frames,
                            frame_offsets[aligned_row % jist_input_frames],
                            second,
                            frame_offsets.back()};
  };
  return retrieveRefinedJist(sequence_descriptors,
                             sequences,
                             threshold,
                             positive_distance,
                             positive_yaw_difference,
                             min_time_separation,
                             select_adaptseq);
}

void writeJistRefinementCandidatesCsv(const fs::path& output_path,
                                      const cv::Mat& sequence_descriptors,
                                      const cv::Mat& frame_descriptors,
                                      const std::vector<Sequence>& sequences,
                                      const std::vector<Dataset>& datasets,
                                      size_t jist_input_frames,
                                      double threshold,
                                      double positive_distance,
                                      double positive_yaw_difference,
                                      double min_time_separation,
                                      const CandidateRule& rule,
                                      bool rank_before_exclusion) {
  if (output_path.empty()) {
    return;
  }
  if (!output_path.parent_path().empty()) {
    fs::create_directories(output_path.parent_path());
  }
  std::ofstream output(output_path);
  if (!output) {
    throw std::runtime_error("Failed to open JIST refinement candidate CSV: " + output_path.string());
  }

  const std::vector<size_t> frame_offsets = jistFrameOffsets(sequences.front().images.size(), jist_input_frames);
  output << "first_sequence,second_sequence,first_dataset,second_dataset,sequence_score,last_frame_score,"
            "refined_frame_score,similarity_gain,last_positive,refined_positive,last_distance_m,"
            "refined_distance_m,last_yaw_degrees,refined_yaw_degrees,first_selected_input_frame,"
            "second_selected_input_frame,first_selected_offset,second_selected_offset,last_first_timestamp,"
            "last_second_timestamp,refined_first_timestamp,refined_second_timestamp,last_first_image,"
            "last_second_image,refined_first_image,refined_second_image,middle_first_image,middle_second_image,"
            "middle_positive,rank2_first_image,rank2_second_image,rank2_positive,rank2_frame_score\n";

  const auto matches = keepBestMatchPerRobot(retrieveMethod(sequence_descriptors,
                                                            sequences,
                                                            threshold,
                                                            positive_distance,
                                                            positive_yaw_difference,
                                                            min_time_separation),
                                            rule);
  const size_t middle = frame_offsets[jist_input_frames / 2];
  for (const auto& match : matches.detections) {
    const size_t first = match.first_sequence;
    const size_t second = match.second_sequence;
    const auto& first_sequence = sequences[first];
    const auto& second_sequence = sequences[second];
    const double sequence_score = match.retrieval_score;
    std::vector<double> similarities(jist_input_frames * jist_input_frames);
    for (size_t first_frame = 0; first_frame < jist_input_frames; ++first_frame) {
      const int first_row = first * static_cast<int>(jist_input_frames) + static_cast<int>(first_frame);
      for (size_t second_frame = 0; second_frame < jist_input_frames; ++second_frame) {
        const int second_row = second * static_cast<int>(jist_input_frames) + static_cast<int>(second_frame);
        similarities[first_frame * jist_input_frames + second_frame] =
            frame_descriptors.row(first_row).dot(frame_descriptors.row(second_row));
      }
    }

    // The last-frame score below is read before the exclusion; the pair of last
    // frames is never excluded.
    const double last_frame_score = similarities.back();
    // Reproduce the paper's PR sweep on request. In both modes a same-robot
    // detection within the time exclusion still counts as a false positive.
    if (!rank_before_exclusion) {
      excludeSameRunFramePairs(similarities, first_sequence, second_sequence, frame_offsets, min_time_separation);
    }
    const FramePair selected = selectArgmaxFramePair(similarities, jist_input_frames);
    const size_t first_offset = frame_offsets[selected.first];
    const size_t second_offset = frame_offsets[selected.second];
    const Pose& refined_first_pose = first_sequence.frame_poses[first_offset];
    const Pose& refined_second_pose = second_sequence.frame_poses[second_offset];
    const double last_distance = translationDistance(first_sequence.pose, second_sequence.pose);
    const double refined_distance = translationDistance(refined_first_pose, refined_second_pose);
    const double last_yaw = yawDifference(first_sequence.pose, second_sequence.pose);
    const double refined_yaw = yawDifference(refined_first_pose, refined_second_pose);
    const bool last_positive = last_distance <= positive_distance && last_yaw <= positive_yaw_difference;
    const bool refined_temporally_eligible =
        first_sequence.dataset_index != second_sequence.dataset_index ||
        second_sequence.frame_timestamps[second_offset] - first_sequence.frame_timestamps[first_offset] >=
            min_time_separation;
    const bool refined_positive = refined_temporally_eligible && refined_distance <= positive_distance &&
                                  refined_yaw <= positive_yaw_difference;
    const double refined_frame_score = similarities[selected.first * jist_input_frames + selected.second];

    // Remove only the winning cell. The runner-up may reuse one image.
    similarities[selected.first * jist_input_frames + selected.second] = -std::numeric_limits<double>::infinity();
    const auto runner_up = selectArgmaxFramePair(similarities, jist_input_frames);
    const double rank2_score = similarities[runner_up.first * jist_input_frames + runner_up.second];
    const auto positive = [&](size_t a, size_t b) {
      return (first_sequence.dataset_index != second_sequence.dataset_index ||
              second_sequence.frame_timestamps[b] - first_sequence.frame_timestamps[a] >= min_time_separation) &&
             translationDistance(first_sequence.frame_poses[a], second_sequence.frame_poses[b]) <= positive_distance &&
             yawDifference(first_sequence.frame_poses[a], second_sequence.frame_poses[b]) <= positive_yaw_difference;
    };

    output << first << ',' << second << ',' << datasets[first_sequence.dataset_index].name << ','
           << datasets[second_sequence.dataset_index].name << ',' << std::setprecision(9) << sequence_score << ','
           << last_frame_score << ',' << refined_frame_score << ',' << refined_frame_score - last_frame_score << ','
           << static_cast<int>(last_positive) << ',' << static_cast<int>(refined_positive) << ',' << last_distance
           << ',' << refined_distance << ',' << last_yaw * 180.0 / std::acos(-1.0) << ','
           << refined_yaw * 180.0 / std::acos(-1.0) << ',' << selected.first << ',' << selected.second << ','
           << first_offset << ',' << second_offset << ',' << first_sequence.timestamp << ','
           << second_sequence.timestamp << ',' << first_sequence.frame_timestamps[first_offset] << ','
           << second_sequence.frame_timestamps[second_offset] << ',' << first_sequence.images.back().string() << ','
           << second_sequence.images.back().string() << ',' << first_sequence.images[first_offset].string() << ','
           << second_sequence.images[second_offset].string() << ','
           << first_sequence.images[middle].string() << ',' << second_sequence.images[middle].string() << ','
           << positive(middle, middle) << ',';
    if (std::isfinite(rank2_score)) {
      const size_t a = frame_offsets[runner_up.first];
      const size_t b = frame_offsets[runner_up.second];
      output << first_sequence.images[a].string() << ',' << second_sequence.images[b].string() << ','
             << positive(a, b) << ',' << rank2_score;
    } else {
      output << ",,,";
    }
    output << '\n';
  }
}

class GeometricVerifier {
 public:
  GeometricVerifier(xfeat::XFeatTRT& extractor, xfeat::LighterGlueTRT& matcher, const VerificationParams& params)
      : extractor_(extractor), matcher_(matcher), params_(params) {}

  RetrievalResult filter(const RetrievalResult& input) {
    RetrievalResult output;
    output.candidate_pairs = input.candidate_pairs;
    output.detections.reserve(input.detections.size());
    for (const Detection& detection : input.detections) {
      ++stats_.requested_pairs;
      if (detection.first_image == nullptr || detection.second_image == nullptr) {
        throw std::logic_error("Geometric-verification detection has no image path");
      }
      if (verify(*detection.first_image, *detection.second_image)) {
        ++stats_.accepted_requests;
        output.detections.push_back(detection);
      }
    }
    return output;
  }

  const VerificationStats& stats() const { return stats_; }

 private:
  struct CachedFeatures {
    xfeat::DetectionResult detection;
    std::array<float, 2> image_size{};
  };

  struct PairDecision {
    bool accepted = false;
    size_t matches = 0;
    size_t inliers = 0;
  };

  CachedFeatures features(const fs::path& image_path) {
    const std::string key = image_path.string();
    const auto found = feature_cache_.find(key);
    if (found != feature_cache_.end()) {
      return found->second;
    }

    cv::Mat image = cv::imread(key, cv::IMREAD_COLOR);
    if (image.empty()) {
      throw std::runtime_error("Failed to read verification image: " + key);
    }
    const auto start = std::chrono::steady_clock::now();
    CachedFeatures result;
    result.detection = extractor_.detect_and_compute(image, params_.xfeat_top_k);
    stats_.feature_extraction_ms +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    result.image_size = {static_cast<float>(image.cols), static_cast<float>(image.rows)};
    ++stats_.feature_extractions;
    feature_cache_.emplace(key, result);
    return result;
  }

  bool verify(const fs::path& first_image, const fs::path& second_image) {
    const std::string pair_key = first_image.string() + '\n' + second_image.string();
    const auto cached = pair_cache_.find(pair_key);
    if (cached != pair_cache_.end()) {
      ++stats_.pair_cache_hits;
      return cached->second.accepted;
    }

    ++stats_.unique_pairs;
    const CachedFeatures first = features(first_image);
    const CachedFeatures second = features(second_image);
    const auto match_start = std::chrono::steady_clock::now();
    const std::vector<std::vector<int>> match_indices =
        matcher_.match(first.detection, first.image_size, second.detection, second.image_size);
    stats_.lighterglue_ms +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - match_start).count();

    std::vector<cv::Point2f> first_points;
    std::vector<cv::Point2f> second_points;
    for (size_t first_index = 0; first_index < match_indices.size(); ++first_index) {
      for (const int second_index : match_indices[first_index]) {
        first_points.emplace_back(first.detection.keypoints.at<float>(static_cast<int>(first_index), 0),
                                  first.detection.keypoints.at<float>(static_cast<int>(first_index), 1));
        second_points.emplace_back(second.detection.keypoints.at<float>(second_index, 0),
                                   second.detection.keypoints.at<float>(second_index, 1));
      }
    }

    PairDecision decision;
    decision.matches = first_points.size();
    if (decision.matches >= static_cast<size_t>(params_.minimum_matches)) {
      cv::Mat inlier_mask;
      const auto ransac_start = std::chrono::steady_clock::now();
      const cv::Mat fundamental = cv::findFundamentalMat(first_points,
                                                         second_points,
                                                         cv::FM_RANSAC,
                                                         params_.ransac_reprojection_threshold,
                                                         params_.ransac_confidence,
                                                         params_.ransac_max_iterations,
                                                         inlier_mask);
      stats_.ransac_ms +=
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ransac_start).count();
      if (!fundamental.empty() && !inlier_mask.empty()) {
        decision.inliers = static_cast<size_t>(cv::countNonZero(inlier_mask));
        const double inlier_ratio = static_cast<double>(decision.inliers) / decision.matches;
        decision.accepted = decision.inliers >= static_cast<size_t>(params_.minimum_inliers) &&
                            inlier_ratio >= params_.minimum_inlier_ratio;
      }
    }
    pair_cache_.emplace(pair_key, decision);
    return decision.accepted;
  }

  xfeat::XFeatTRT& extractor_;
  xfeat::LighterGlueTRT& matcher_;
  VerificationParams params_;
  VerificationStats stats_;
  std::unordered_map<std::string, CachedFeatures> feature_cache_;
  std::unordered_map<std::string, PairDecision> pair_cache_;
};

double ratio(uint64_t numerator, uint64_t denominator) {
  if (denominator == 0) {
    return std::numeric_limits<double>::quiet_NaN();
  }
  return static_cast<double>(numerator) / static_cast<double>(denominator);
}

MetricRates rates(const Metrics& metrics) {
  MetricRates result;
  result.recall = ratio(metrics.detected_ground_truth_loops, metrics.ground_truth_loops);
  result.precision = ratio(metrics.correct_predicted_positives, metrics.predicted_positives);
  if (std::isfinite(result.recall) && std::isfinite(result.precision) && result.recall + result.precision > 0.0) {
    result.f1 = 2.0 * result.recall * result.precision / (result.recall + result.precision);
  }
  return result;
}

bool datasetsMatchScope(size_t first_dataset, size_t second_dataset, EvaluationScope scope) {
  if (scope == EvaluationScope::kAll) {
    return true;
  }
  const bool same_dataset = first_dataset == second_dataset;
  return scope == EvaluationScope::kIntraDataset ? same_dataset : !same_dataset;
}

std::string evaluationScopeName(EvaluationScope scope) {
  if (scope == EvaluationScope::kIntraDataset) {
    return "intra";
  }
  if (scope == EvaluationScope::kInterDataset) {
    return "inter";
  }
  return "all";
}

std::vector<GroundTruthLoop> filterGroundTruthScope(const std::vector<GroundTruthLoop>& loops, EvaluationScope scope) {
  if (scope == EvaluationScope::kAll) {
    return loops;
  }
  std::vector<GroundTruthLoop> filtered;
  filtered.reserve(loops.size());
  for (const GroundTruthLoop& loop : loops) {
    GroundTruthLoop scoped_loop;
    scoped_loop.query_dataset = loop.query_dataset;
    scoped_loop.query_timestamp = loop.query_timestamp;
    std::copy_if(loop.references.begin(),
                 loop.references.end(),
                 std::back_inserter(scoped_loop.references),
                 [&](const GroundTruthReference& reference) {
                   return datasetsMatchScope(reference.dataset, loop.query_dataset, scope);
                 });
    if (!scoped_loop.references.empty()) {
      filtered.push_back(std::move(scoped_loop));
    }
  }
  return filtered;
}

std::vector<Metrics> evaluatePrecisionRecallThresholds(const RetrievalResult& retrieval,
                                                       const std::vector<GroundTruthLoop>& ground_truth_loops,
                                                       double assignment_tolerance,
                                                       const std::vector<double>& thresholds,
                                                       EvaluationScope scope) {
  const auto dataset_pair_key = [](size_t first_dataset, size_t second_dataset) {
    return (static_cast<uint64_t>(first_dataset) << 32U) | static_cast<uint64_t>(second_dataset);
  };
  std::vector<double> prediction_scores;
  std::vector<double> correct_scores;
  prediction_scores.reserve(retrieval.detections.size());
  std::unordered_map<uint64_t, std::vector<const Detection*>> correct_by_dataset_pair;
  for (const Detection& detection : retrieval.detections) {
    if (!datasetsMatchScope(detection.first_dataset, detection.second_dataset, scope)) {
      continue;
    }
    prediction_scores.push_back(detection.retrieval_score);
    if (detection.selected_frame_positive) {
      correct_scores.push_back(detection.retrieval_score);
      correct_by_dataset_pair[dataset_pair_key(detection.first_dataset, detection.second_dataset)].push_back(
          &detection);
    }
  }
  for (auto& [_, pair_detections] : correct_by_dataset_pair) {
    std::sort(pair_detections.begin(), pair_detections.end(), [](const Detection* lhs, const Detection* rhs) {
      return lhs->second_time < rhs->second_time;
    });
  }

  std::vector<double> best_loop_scores;
  best_loop_scores.reserve(ground_truth_loops.size());
  for (const GroundTruthLoop& loop : ground_truth_loops) {
    double best_score = -std::numeric_limits<double>::infinity();
    for (const GroundTruthReference& reference : loop.references) {
      const auto found = correct_by_dataset_pair.find(dataset_pair_key(reference.dataset, loop.query_dataset));
      if (found == correct_by_dataset_pair.end()) {
        continue;
      }
      const auto& pair_detections = found->second;
      auto detection = std::lower_bound(
          pair_detections.begin(),
          pair_detections.end(),
          loop.query_timestamp - assignment_tolerance,
          [](const Detection* candidate, double timestamp) { return candidate->second_time < timestamp; });
      for (; detection != pair_detections.end() &&
             (*detection)->second_time <= loop.query_timestamp + assignment_tolerance;
           ++detection) {
        if (std::abs((*detection)->first_time - reference.timestamp) <= assignment_tolerance) {
          best_score = std::max(best_score, (*detection)->retrieval_score);
        }
      }
    }
    best_loop_scores.push_back(best_score);
  }

  std::sort(prediction_scores.begin(), prediction_scores.end());
  std::sort(correct_scores.begin(), correct_scores.end());
  std::sort(best_loop_scores.begin(), best_loop_scores.end());
  const auto count_at_or_above = [](const std::vector<double>& scores, double threshold) {
    return static_cast<uint64_t>(
        std::distance(std::lower_bound(scores.begin(), scores.end(), threshold), scores.end()));
  };

  std::vector<Metrics> curve;
  curve.reserve(thresholds.size());
  for (const double threshold : thresholds) {
    Metrics metrics;
    metrics.candidate_pairs = retrieval.candidate_pairs;
    metrics.ground_truth_loops = ground_truth_loops.size();
    metrics.predicted_positives = count_at_or_above(prediction_scores, threshold);
    metrics.correct_predicted_positives = count_at_or_above(correct_scores, threshold);
    metrics.detected_ground_truth_loops = count_at_or_above(best_loop_scores, threshold);
    metrics.false_positives = metrics.predicted_positives - metrics.correct_predicted_positives;
    metrics.false_negatives = metrics.ground_truth_loops - metrics.detected_ground_truth_loops;
    curve.push_back(metrics);
  }
  return curve;
}

std::vector<double> descendingThresholds(double minimum, double maximum, size_t count) {
  std::vector<double> thresholds;
  thresholds.reserve(count);
  for (size_t index = 0; index < count; ++index) {
    const double fraction = static_cast<double>(index) / static_cast<double>(count - 1);
    thresholds.push_back(maximum - fraction * (maximum - minimum));
  }
  return thresholds;
}

void writePrecisionRecallCurveHeader(std::ostream& output) {
  output << "method,evaluation_mode,evaluation_scope,verification_stage,n_seq,threshold,candidate_pairs,"
            "ground_truth_loops,"
            "detected_ground_truth_loops,correct_predicted_positives,predicted_positives,false_positives,"
            "false_negatives,recall,precision,f1\n";
}

void writePrecisionRecallCurveRows(std::ostream& output,
                                   const std::string& method,
                                   const std::string& evaluation_mode,
                                   const std::string& verification_stage,
                                   size_t n_seq,
                                   const RetrievalResult& base_retrieval,
                                   const std::vector<GroundTruthLoop>& ground_truth_loops,
                                   double gt_sample_period,
                                   double threshold_minimum,
                                   double threshold_maximum,
                                   size_t threshold_count) {
  for (const EvaluationScope scope :
       {EvaluationScope::kAll, EvaluationScope::kIntraDataset, EvaluationScope::kInterDataset}) {
    const std::vector<GroundTruthLoop> scoped_ground_truth = filterGroundTruthScope(ground_truth_loops, scope);
    const std::vector<double> thresholds = descendingThresholds(threshold_minimum, threshold_maximum, threshold_count);
    const std::vector<Metrics> curve =
        evaluatePrecisionRecallThresholds(base_retrieval, scoped_ground_truth, gt_sample_period, thresholds, scope);
    for (size_t index = 0; index < thresholds.size(); ++index) {
      const double threshold = thresholds[index];
      const Metrics& metrics = curve[index];
      const MetricRates metric_rates = rates(metrics);
      output << method << ',' << evaluation_mode << ',' << evaluationScopeName(scope) << ',' << verification_stage
             << ',' << n_seq << ',' << std::setprecision(9) << threshold << ',' << metrics.candidate_pairs << ','
             << metrics.ground_truth_loops << ',' << metrics.detected_ground_truth_loops << ','
             << metrics.correct_predicted_positives << ',' << metrics.predicted_positives << ','
             << metrics.false_positives << ',' << metrics.false_negatives << ',' << metric_rates.recall << ','
             << metric_rates.precision << ',' << metric_rates.f1 << '\n';
    }
  }
}

std::vector<std::string> splitCsvLine(std::string line) {
  if (!line.empty() && line.back() == '\r') {
    line.pop_back();
  }
  if (line.find('"') != std::string::npos) {
    throw std::runtime_error("Quoted CSV fields are not supported in external detections: " + line);
  }
  std::vector<std::string> fields;
  std::string field;
  std::istringstream stream(line);
  while (std::getline(stream, field, ',')) {
    fields.push_back(field);
  }
  if (!line.empty() && line.back() == ',') {
    fields.emplace_back();
  }
  return fields;
}

// Reads detections produced by another pipeline (for example the official
// CaseVPR Python implementation) and scores them with the same pose, temporal
// eligibility and GT rules as the built-in methods. Each row is one predicted
// image pair; its two images must belong to datasets passed with --datasets.
RetrievalResult readExternalDetections(const fs::path& csv_path,
                                       const std::vector<Dataset>& datasets,
                                       double pose_max_dt,
                                       double positive_distance,
                                       double positive_yaw_difference,
                                       double min_time_separation) {
  std::ifstream input(csv_path);
  if (!input) {
    throw std::runtime_error("Failed to open external detections CSV: " + csv_path.string());
  }
  std::string line;
  if (!std::getline(input, line)) {
    throw std::runtime_error("External detections CSV is empty: " + csv_path.string());
  }
  const std::vector<std::string> header = splitCsvLine(line);
  const auto column = [&](const std::string& name) {
    const auto found = std::find(header.begin(), header.end(), name);
    if (found == header.end()) {
      throw std::runtime_error("External detections CSV lacks column '" + name + "': " + csv_path.string());
    }
    return static_cast<size_t>(std::distance(header.begin(), found));
  };
  const size_t first_dataset_column = column("first_dataset");
  const size_t second_dataset_column = column("second_dataset");
  const size_t first_image_column = column("first_image");
  const size_t second_image_column = column("second_image");
  const size_t score_column = column("score");

  std::unordered_map<std::string, size_t> dataset_indices;
  for (size_t index = 0; index < datasets.size(); ++index) {
    dataset_indices.emplace(datasets[index].name, index);
  }
  const auto dataset_index = [&](const std::string& name) {
    const auto found = dataset_indices.find(name);
    if (found == dataset_indices.end()) {
      throw std::runtime_error("External detection refers to dataset '" + name + "', which is not in --datasets");
    }
    return found->second;
  };

  RetrievalResult result;
  size_t line_number = 1;
  while (std::getline(input, line)) {
    ++line_number;
    if (line.empty()) {
      continue;
    }
    const std::vector<std::string> fields = splitCsvLine(line);
    if (fields.size() != header.size()) {
      throw std::runtime_error("External detections CSV line " + std::to_string(line_number) + " has " +
                               std::to_string(fields.size()) + " fields; expected " + std::to_string(header.size()));
    }
    size_t first_dataset = dataset_index(fields[first_dataset_column]);
    size_t second_dataset = dataset_index(fields[second_dataset_column]);
    double first_time = imageTimestampSeconds(fs::path(fields[first_image_column]));
    double second_time = imageTimestampSeconds(fs::path(fields[second_image_column]));
    // GT loops are oriented from an earlier-or-equal dataset to the query dataset,
    // and from an older to a newer image within one dataset.
    if (first_dataset > second_dataset || (first_dataset == second_dataset && first_time > second_time)) {
      std::swap(first_dataset, second_dataset);
      std::swap(first_time, second_time);
    }
    const Pose first_pose = nearestPose(datasets[first_dataset].poses, first_time, pose_max_dt, nullptr);
    const Pose second_pose = nearestPose(datasets[second_dataset].poses, second_time, pose_max_dt, nullptr);

    Detection detection;
    detection.first_dataset = first_dataset;
    detection.second_dataset = second_dataset;
    detection.first_time = first_time;
    detection.second_time = second_time;
    detection.retrieval_score = std::stod(fields[score_column]);
    if (!std::isfinite(detection.retrieval_score)) {
      throw std::runtime_error("External detection score is not finite on line " + std::to_string(line_number));
    }
    const bool temporally_eligible = first_dataset != second_dataset || second_time - first_time >= min_time_separation;
    detection.selected_frame_positive = temporally_eligible &&
                                        translationDistance(first_pose, second_pose) <= positive_distance &&
                                        yawDifference(first_pose, second_pose) <= positive_yaw_difference;
    result.detections.push_back(detection);
  }
  return result;
}

void writePrecisionRecallCurveCsv(const fs::path& output_path,
                                  size_t n_seq,
                                  const std::vector<GroundTruthLoop>& ground_truth_loops,
                                  double gt_sample_period,
                                  double temporal_match_tolerance,
                                  const RetrievalResult& jist_last_retrieval,
                                  const RetrievalResult& jist_frame_argmax_retrieval,
                                  const RetrievalResult& jist_adaptseq_retrieval,
                                  const RetrievalResult& mixvpr_last_retrieval,
                                  const RetrievalResult& salad_last_retrieval,
                                  double jist_threshold_minimum,
                                  double jist_threshold_maximum,
                                  double mixvpr_threshold_minimum,
                                  double mixvpr_threshold_maximum,
                                  double salad_threshold_minimum,
                                  double salad_threshold_maximum,
                                  size_t threshold_count,
                                  const std::string& verification_stage) {
  if (!output_path.parent_path().empty()) {
    fs::create_directories(output_path.parent_path());
  }
  std::ofstream output(output_path);
  if (!output) {
    throw std::runtime_error("Failed to open precision-recall CSV: " + output_path.string());
  }
  writePrecisionRecallCurveHeader(output);

  const auto write_curve = [&](const std::string& method,
                               const std::string& evaluation_mode,
                               const RetrievalResult& base_retrieval,
                               double threshold_minimum,
                               double threshold_maximum) {
    writePrecisionRecallCurveRows(output,
                                  method,
                                  evaluation_mode,
                                  verification_stage,
                                  n_seq,
                                  base_retrieval,
                                  ground_truth_loops,
                                  gt_sample_period,
                                  threshold_minimum,
                                  threshold_maximum,
                                  threshold_count);
  };

  if (n_seq != 0) {
    write_curve("JIST", "last-frame", jist_last_retrieval, jist_threshold_minimum, jist_threshold_maximum);
    write_curve("JIST", "frame-argmax", jist_frame_argmax_retrieval, jist_threshold_minimum, jist_threshold_maximum);
    write_curve("JIST", "adaptseq-v2", jist_adaptseq_retrieval, jist_threshold_minimum, jist_threshold_maximum);
  }
  write_curve("MixVPR",
              n_seq == 0 ? "every-frame" : "last-frame",
              mixvpr_last_retrieval,
              mixvpr_threshold_minimum,
              mixvpr_threshold_maximum);
  if (n_seq != 0) {
    write_curve("SALAD", "last-frame", salad_last_retrieval, salad_threshold_minimum, salad_threshold_maximum);
  }
}

// Base detections of grouped methods with their groups and selected frames
// (--pr-detections-csv), for comparing frame selections offline.
void writeDetectionsCsv(const fs::path& output_path,
                        const std::vector<Dataset>& datasets,
                        const std::vector<std::tuple<std::string, std::string, const RetrievalResult*>>& methods) {
  if (!output_path.parent_path().empty()) {
    fs::create_directories(output_path.parent_path());
  }
  std::ofstream output(output_path);
  if (!output) {
    throw std::runtime_error("Failed to open detections CSV: " + output_path.string());
  }
  output << "method,evaluation_mode,first_dataset,second_dataset,first_group_image,second_group_image,first_image,"
            "second_image,retrieval_score\n";
  for (const auto& [method, mode, retrieval] : methods) {
    for (const Detection& detection : retrieval->detections) {
      output << method << ',' << mode << ',' << datasets[detection.first_dataset].name << ','
             << datasets[detection.second_dataset].name << ',' << detection.first_group_image->string() << ','
             << detection.second_group_image->string() << ',' << detection.first_image->string() << ','
             << detection.second_image->string() << ',' << std::setprecision(9) << detection.retrieval_score << '\n';
    }
  }
}

// Rows of a further grouped method, appended to a CSV that
// writePrecisionRecallCurveCsv() has just written.
void appendPrecisionRecallCurveRows(const fs::path& output_path,
                                    const std::string& method,
                                    const std::string& evaluation_mode,
                                    const std::string& verification_stage,
                                    size_t n_seq,
                                    const RetrievalResult& retrieval,
                                    const std::vector<GroundTruthLoop>& ground_truth_loops,
                                    double gt_sample_period,
                                    double threshold_minimum,
                                    double threshold_maximum,
                                    size_t threshold_count) {
  std::ofstream output(output_path, std::ios::app);
  if (!output) {
    throw std::runtime_error("Failed to append to precision-recall CSV: " + output_path.string());
  }
  writePrecisionRecallCurveRows(output,
                                method,
                                evaluation_mode,
                                verification_stage,
                                n_seq,
                                retrieval,
                                ground_truth_loops,
                                gt_sample_period,
                                threshold_minimum,
                                threshold_maximum,
                                threshold_count);
}

std::string percent(double value) {
  if (!std::isfinite(value)) {
    return "n/a";
  }
  std::ostringstream output;
  output << std::fixed << std::setprecision(2) << value * 100.0 << '%';
  return output.str();
}

void printMetrics(const std::string& method, double threshold, const Metrics& metrics) {
  const MetricRates result = rates(metrics);
  std::cout << std::left << std::setw(18) << method << std::right << std::setw(10) << std::fixed << std::setprecision(3)
            << threshold << std::setw(10) << metrics.ground_truth_loops << std::setw(12) << percent(result.recall)
            << std::setw(12) << percent(result.precision) << std::setw(12) << percent(result.f1) << std::setw(11)
            << metrics.detected_ground_truth_loops << std::setw(12) << metrics.correct_predicted_positives
            << std::setw(10) << metrics.false_positives << '\n';
}

void writeGroundTruthLoopsCsv(const fs::path& output_path,
                              const std::vector<GroundTruthLoop>& loops,
                              const std::vector<Dataset>& datasets) {
  if (output_path.empty()) {
    return;
  }
  if (!output_path.parent_path().empty()) {
    fs::create_directories(output_path.parent_path());
  }
  std::ofstream output(output_path);
  if (!output) {
    throw std::runtime_error("Failed to open GT-loop CSV: " + output_path.string());
  }
  output << "loop_id,query_dataset,query_timestamp,reference_count,reference_dataset,reference_timestamp,distance_m,"
            "yaw_difference_degrees\n";
  for (size_t index = 0; index < loops.size(); ++index) {
    const GroundTruthLoop& loop = loops[index];
    for (const GroundTruthReference& reference : loop.references) {
      output << index << ',' << datasets[loop.query_dataset].name << ',' << std::fixed << std::setprecision(6)
             << loop.query_timestamp << ',' << loop.references.size() << ',' << datasets[reference.dataset].name << ','
             << reference.timestamp << ',' << reference.distance << ','
             << reference.yaw_difference * 180.0 / std::acos(-1.0) << '\n';
    }
  }
}

void writeMetricsCsv(const fs::path& output_path,
                     size_t dataset_count,
                     size_t n_skip,
                     size_t n_seq,
                     size_t jist_input_frames,
                     size_t sequence_count,
                     double gt_sample_period,
                     double temporal_match_tolerance,
                     double positive_yaw_degrees,
                     const Metrics& jist_last_metrics,
                     const Metrics& jist_last_verified_metrics,
                     const Metrics& jist_any_metrics,
                     const Metrics& jist_any_verified_metrics,
                     const Metrics& jist_frame_argmax_metrics,
                     const Metrics& jist_frame_argmax_verified_metrics,
                     const Metrics& jist_adaptseq_metrics,
                     const Metrics& jist_adaptseq_verified_metrics,
                     const Metrics& mixvpr_last_metrics,
                     const Metrics& mixvpr_last_verified_metrics,
                     const Metrics& salad_last_metrics,
                     const Metrics& salad_last_verified_metrics,
                     double jist_threshold,
                     double mixvpr_threshold,
                     double salad_threshold,
                     double jist_inference_ms,
                     double mixvpr_inference_ms,
                     double salad_inference_ms,
                     const VerificationParams& verification_params,
                     const VerificationStats& verification_stats) {
  if (!output_path.parent_path().empty()) {
    fs::create_directories(output_path.parent_path());
  }
  std::ofstream output(output_path);
  if (!output) {
    throw std::runtime_error("Failed to open metrics CSV: " + output_path.string());
  }

  output << "method,evaluation_mode,verification_stage,datasets,n_skip,n_seq,jist_input_frames,sequences,"
            "candidate_pairs,"
            "ground_truth_loops,threshold,detected_ground_truth_loops,correct_predicted_positives,"
            "predicted_positives,false_positives,false_negatives,recall,precision,f1,gt_sample_period_seconds,"
            "temporal_match_tolerance_seconds,positive_yaw_degrees,inference_ms,ms_per_sequence,"
            "verification_xfeat_top_k,verification_minimum_matches,verification_minimum_inliers,"
            "verification_minimum_inlier_ratio,verification_ransac_reprojection_threshold_pixels,"
            "verification_requested_pairs,verification_accepted_requests,verification_unique_pairs,"
            "verification_pair_cache_hits,verification_feature_extractions,verification_ms\n";
  const auto write_row = [&](const std::string& method,
                             const std::string& evaluation_mode,
                             const std::string& verification_stage,
                             const Metrics& metrics,
                             double threshold,
                             double inference_ms) {
    const MetricRates result = rates(metrics);
    const double verification_ms =
        verification_stats.feature_extraction_ms + verification_stats.lighterglue_ms + verification_stats.ransac_ms;
    output << method << ',' << evaluation_mode << ',' << verification_stage << ',' << dataset_count << ',' << n_skip
           << ',' << n_seq << ',' << jist_input_frames << ',' << sequence_count << ',' << metrics.candidate_pairs << ','
           << metrics.ground_truth_loops << ',' << std::setprecision(9) << threshold << ','
           << metrics.detected_ground_truth_loops << ',' << metrics.correct_predicted_positives << ','
           << metrics.predicted_positives << ',' << metrics.false_positives << ',' << metrics.false_negatives << ','
           << result.recall << ',' << result.precision << ',' << result.f1 << ',' << gt_sample_period << ','
           << temporal_match_tolerance << ',' << positive_yaw_degrees << ',' << inference_ms << ','
           << inference_ms / sequence_count << ',' << verification_params.xfeat_top_k << ','
           << verification_params.minimum_matches << ',' << verification_params.minimum_inliers << ','
           << verification_params.minimum_inlier_ratio << ',' << verification_params.ransac_reprojection_threshold
           << ',' << verification_stats.requested_pairs << ',' << verification_stats.accepted_requests << ','
           << verification_stats.unique_pairs << ',' << verification_stats.pair_cache_hits << ','
           << verification_stats.feature_extractions << ','
           << (verification_stage == "verified" ? verification_ms : 0.0) << '\n';
  };
  write_row("JIST", "last-frame", "retrieval", jist_last_metrics, jist_threshold, jist_inference_ms);
  write_row("JIST", "last-frame", "verified", jist_last_verified_metrics, jist_threshold, jist_inference_ms);
  write_row("JIST", "temporal-any", "retrieval", jist_any_metrics, jist_threshold, jist_inference_ms);
  write_row("JIST", "temporal-any", "verified", jist_any_verified_metrics, jist_threshold, jist_inference_ms);
  write_row("JIST", "frame-argmax", "retrieval", jist_frame_argmax_metrics, jist_threshold, jist_inference_ms);
  write_row("JIST", "frame-argmax", "verified", jist_frame_argmax_verified_metrics, jist_threshold, jist_inference_ms);
  write_row("JIST", "adaptseq-v2", "retrieval", jist_adaptseq_metrics, jist_threshold, jist_inference_ms);
  write_row("JIST", "adaptseq-v2", "verified", jist_adaptseq_verified_metrics, jist_threshold, jist_inference_ms);
  write_row("MixVPR", "last-frame", "retrieval", mixvpr_last_metrics, mixvpr_threshold, mixvpr_inference_ms);
  write_row("MixVPR", "last-frame", "verified", mixvpr_last_verified_metrics, mixvpr_threshold, mixvpr_inference_ms);
  write_row("SALAD", "last-frame", "retrieval", salad_last_metrics, salad_threshold, salad_inference_ms);
  write_row("SALAD", "last-frame", "verified", salad_last_verified_metrics, salad_threshold, salad_inference_ms);
}

}  // namespace

int main(int argc, char** argv) {
  fs::path dataset_root = "/data/graco";
  std::vector<std::string> dataset_names = {
      "ground-01", "ground-02", "ground-03", "ground-04", "ground-05", "ground-06"};
  fs::path jist_engine_path = "onnx_model/trt/JIST_r18_512_seqgem_frames_fp16.engine";
  fs::path mixvpr_engine_path = "onnx_model/trt/mixvpr_resnet50_512d_fp16.engine";
  fs::path salad_engine_path = "onnx_model/trt/dino_salad_512_32_544d_fp16.engine";
  fs::path casevpr_backbone_engine_path;
  fs::path casevpr_encoder_engine_path;
  fs::path xfeat_engine_path = "onnx_model/trt/xfeat_320x224_fp16.engine";
  fs::path lighterglue_engine_path = "onnx_model/trt/lg_320x224_dyn_fp16.engine";
  size_t n_skip = 5;
  size_t n_seq = 5;
  size_t max_sequences = 0;
  double pose_max_dt = 0.02;
  bool skip_unposed_images = false;
  double positive_distance = 5.0;
  double positive_yaw_degrees = 30.0;
  double min_time_separation = 30.0;
  size_t adaptseq_neighbor_window = 4;
  double gt_sample_period = 1.0;
  double recall_tolerance = 0.0;
  double temporal_match_tolerance = 5.0;
  VerificationParams verification_params;
  double jist_threshold = 0.9;
  double mixvpr_threshold = 0.6;
  double salad_threshold = 0.7;
  fs::path metrics_csv;
  fs::path gt_loops_csv;
  fs::path pr_curve_csv;
  fs::path pr_detections_csv;
  bool pr_best_match_per_robot = false;
  bool pr_causal = false;
  fs::path jist_refinement_candidates_csv;
  bool rank_before_exclusion = false;
  size_t pr_threshold_count = 40;
  double pr_jist_threshold_minimum = 0.4;
  double pr_jist_threshold_maximum = 0.99;
  double pr_mixvpr_threshold_minimum = 0.4;
  double pr_mixvpr_threshold_maximum = 0.9;
  double pr_salad_threshold_minimum = 0.0;
  double pr_salad_threshold_maximum = 0.95;
  double pr_casevpr_threshold_minimum = 0.4;
  double pr_casevpr_threshold_maximum = 0.99;
  bool pr_verification_enabled = false;
  bool verbose = false;
  fs::path external_detections_csv;
  std::string external_method = "External";
  std::string external_evaluation_mode = "external";
  double pr_external_threshold_minimum = std::numeric_limits<double>::quiet_NaN();
  double pr_external_threshold_maximum = std::numeric_limits<double>::quiet_NaN();

  po::options_description options("Multi-dataset JIST/MixVPR/SALAD temporal loop-recall benchmark");
  options.add_options()("help,h", "Show this help message")(
      "dataset-root", po::value<fs::path>(&dataset_root)->default_value(dataset_root), "Root of the GRACO datasets")(
      "datasets",
      po::value<std::vector<std::string>>(&dataset_names)
          ->multitoken()
          ->default_value(dataset_names, "ground-01 ground-02 ground-03 ground-04 ground-05 ground-06"),
      "Dataset names; each resolves to <name>_images/camera_left_image_raw and <name>.txt")(
      "jist-engine", po::value<fs::path>(&jist_engine_path)->default_value(jist_engine_path), "JIST TensorRT engine")(
      "mixvpr-engine",
      po::value<fs::path>(&mixvpr_engine_path)->default_value(mixvpr_engine_path),
      "MixVPR ResNet-50 512-D TensorRT engine")(
      "salad-engine",
      po::value<fs::path>(&salad_engine_path)->default_value(salad_engine_path),
      "DINOv2 SALAD compact 544-D TensorRT engine")(
      "casevpr-backbone-engine",
      po::value<fs::path>(&casevpr_backbone_engine_path),
      "Optional CaseVPR CaseNet backbone engine: with --casevpr-encoder-engine, CaseNet runs once per group on "
      "JIST's images and its descriptors go through JIST's retrieval and refinements (PR sweep only)")(
      "casevpr-encoder-engine",
      po::value<fs::path>(&casevpr_encoder_engine_path),
      "Optional CaseVPR CaseNet encoder engine")(
      "xfeat-engine",
      po::value<fs::path>(&xfeat_engine_path)->default_value(xfeat_engine_path),
      "XFeat TensorRT engine used for geometric verification")(
      "lighterglue-engine",
      po::value<fs::path>(&lighterglue_engine_path)->default_value(lighterglue_engine_path),
      "LighterGlue TensorRT engine used for geometric verification")(
      "xfeat-top-k",
      po::value<int>(&verification_params.xfeat_top_k)->default_value(verification_params.xfeat_top_k),
      "Maximum XFeat keypoints per verification image")(
      "verification-min-matches",
      po::value<int>(&verification_params.minimum_matches)->default_value(verification_params.minimum_matches),
      "Minimum LightGlue matches before fundamental-matrix RANSAC")(
      "ransac-min-inliers",
      po::value<int>(&verification_params.minimum_inliers)->default_value(verification_params.minimum_inliers),
      "Minimum RANSAC fundamental-matrix inliers required to accept a retrieval")(
      "ransac-min-inlier-ratio",
      po::value<double>(&verification_params.minimum_inlier_ratio)
          ->default_value(verification_params.minimum_inlier_ratio),
      "Minimum RANSAC inlier-to-LightGlue-match ratio")(
      "ransac-reprojection-threshold",
      po::value<double>(&verification_params.ransac_reprojection_threshold)
          ->default_value(verification_params.ransac_reprojection_threshold),
      "Fundamental-matrix RANSAC reprojection threshold in source-image pixels")(
      "ransac-confidence",
      po::value<double>(&verification_params.ransac_confidence)->default_value(verification_params.ransac_confidence),
      "Fundamental-matrix RANSAC confidence")("ransac-max-iterations",
                                              po::value<int>(&verification_params.ransac_max_iterations)
                                                  ->default_value(verification_params.ransac_max_iterations),
                                              "Maximum fundamental-matrix RANSAC iterations")(
      "n-skip", po::value<size_t>(&n_skip)->default_value(n_skip), "Keep every n_skip-th image within each dataset")(
      "n-seq",
      po::value<size_t>(&n_seq)->default_value(n_seq),
      "Logical sampled-image group size; groups never cross dataset boundaries")(
      "positive-distance",
      po::value<double>(&positive_distance)->default_value(positive_distance),
      "Maximum 3-D translation distance in metres for a GT radius-search match")(
      "positive-yaw-degrees",
      po::value<double>(&positive_yaw_degrees)->default_value(positive_yaw_degrees),
      "Maximum absolute wrapped yaw difference in degrees for a GT match")(
      "min-time-separation",
      po::value<double>(&min_time_separation)->default_value(min_time_separation),
      "Minimum timestamp separation for same-dataset GT loops and detections; not applied across datasets")(
      "gt-sample-period",
      po::value<double>(&gt_sample_period)->default_value(gt_sample_period),
      "Pose-trajectory sampling period in seconds used for method-independent GT loop queries")(
      "recall-tolerance",
      po::value<double>(&recall_tolerance)->default_value(recall_tolerance),
      "Per-endpoint window in seconds within which a correct detection (selected frame within the positive "
      "radius and yaw) credits a GT loop; 0 uses --gt-sample-period. The SLAM evaluation of the paper uses 5")(
      "temporal-match-tolerance",
      po::value<double>(&temporal_match_tolerance)->default_value(temporal_match_tolerance),
      "Per-endpoint timestamp tolerance in seconds for temporal-any matching")(
      "pose-max-dt",
      po::value<double>(&pose_max_dt)->default_value(pose_max_dt),
      "Maximum nearest-pose timestamp error for a sequence's final image")(
      "skip-unposed-images",
      po::bool_switch(&skip_unposed_images),
      "Discard images outside --pose-max-dt before frame downsampling")(
      "jist-threshold",
      po::value<double>(&jist_threshold)->default_value(jist_threshold),
      "JIST cosine-similarity detection threshold")(
      "mixvpr-threshold",
      po::value<double>(&mixvpr_threshold)->default_value(mixvpr_threshold),
      "MixVPR cosine-similarity detection threshold")(
      "salad-threshold",
      po::value<double>(&salad_threshold)->default_value(salad_threshold),
      "SALAD cosine-similarity detection threshold")(
      "max-sequences",
      po::value<size_t>(&max_sequences)->default_value(max_sequences),
      "Process at most this many groups per dataset; 0 processes all complete groups")(
      "adaptseq-kk",
      po::value<size_t>(&adaptseq_neighbor_window)->default_value(adaptseq_neighbor_window),
      "AdaptSeq-V2 neighbour window (CaseVPR's matching_KK): reference frames searched per query-frame step")(
      "metrics-csv", po::value<fs::path>(&metrics_csv), "Write the pre/post-verification metric rows to this CSV")(
      "pr-curve-csv",
      po::value<fs::path>(&pr_curve_csv),
      "Write threshold-swept PR rows; verification is controlled by --pr-enable-verification")(
      "pr-best-match-per-robot",
      po::bool_switch(&pr_best_match_per_robot),
      "PR sweep with the SLAM loop-closure rule: each group (or image at --n-seq 0) is searched in every robot's "
      "database and only its best match there is a candidate; predicted_positives then counts verification "
      "requests")(
      "pr-causal",
      po::bool_switch(&pr_causal),
      "With --pr-best-match-per-robot: a query searches only the groups that arrived before it, time counted from "
      "each robot's first image (bags started together, as in the MAES runs of SB-SLAM), so each inter-robot pair is "
      "compared once, by its later group")(
      "pr-detections-csv",
      po::value<fs::path>(&pr_detections_csv),
      "With --pr-curve-csv: also write the unverified JIST, MixVPR (and CaseVPR) detections at the lowest PR threshold, "
      "with their groups and selected frames (at --n-seq 0, the framewise MixVPR detections)")(
      "jist-refinement-candidates-csv",
      po::value<fs::path>(&jist_refinement_candidates_csv),
      "Write last, middle and top two JIST frame pairs per match")(
      "jist-rank-before-exclusion",
      po::bool_switch(&rank_before_exclusion),
      "Candidate CSV only: apply same-run time separation when scoring, after ranking, as in the paper PR sweep")(
      "pr-enable-verification",
      po::bool_switch(&pr_verification_enabled),
      "Apply XFeat/LightGlue/RANSAC once to the PR sweep's lowest-threshold detection sets")(
      "pr-threshold-count",
      po::value<size_t>(&pr_threshold_count)->default_value(pr_threshold_count),
      "Number of linearly spaced thresholds per PR curve")(
      "pr-jist-threshold-min",
      po::value<double>(&pr_jist_threshold_minimum)->default_value(pr_jist_threshold_minimum),
      "Minimum JIST threshold for PR sweeping")(
      "pr-jist-threshold-max",
      po::value<double>(&pr_jist_threshold_maximum)->default_value(pr_jist_threshold_maximum),
      "Maximum JIST threshold for PR sweeping")(
      "pr-casevpr-threshold-min",
      po::value<double>(&pr_casevpr_threshold_minimum)->default_value(pr_casevpr_threshold_minimum),
      "Minimum CaseVPR sequence-score threshold for PR sweeping")(
      "pr-casevpr-threshold-max",
      po::value<double>(&pr_casevpr_threshold_maximum)->default_value(pr_casevpr_threshold_maximum),
      "Maximum CaseVPR sequence-score threshold for PR sweeping")(
      "pr-mixvpr-threshold-min",
      po::value<double>(&pr_mixvpr_threshold_minimum)->default_value(pr_mixvpr_threshold_minimum),
      "Minimum MixVPR threshold for PR sweeping")(
      "pr-mixvpr-threshold-max",
      po::value<double>(&pr_mixvpr_threshold_maximum)->default_value(pr_mixvpr_threshold_maximum),
      "Maximum MixVPR threshold for PR sweeping")(
      "pr-salad-threshold-min",
      po::value<double>(&pr_salad_threshold_minimum)->default_value(pr_salad_threshold_minimum),
      "Minimum SALAD threshold for PR sweeping")(
      "pr-salad-threshold-max",
      po::value<double>(&pr_salad_threshold_maximum)->default_value(pr_salad_threshold_maximum),
      "Maximum SALAD threshold for PR sweeping")(
      "gt-loops-csv", po::value<fs::path>(&gt_loops_csv), "Write GT loop queries and radius-search references to CSV")(
      "external-detections-csv",
      po::value<fs::path>(&external_detections_csv),
      "Score detections from another pipeline (columns first_dataset, second_dataset, first_image, second_image, "
      "score; higher score is more confident) with the built-in GT and PR rules, write --pr-curve-csv, and exit "
      "without loading any engine")("external-method",
                                    po::value<std::string>(&external_method)->default_value(external_method),
                                    "Method name written to the PR CSV for --external-detections-csv")(
      "external-evaluation-mode",
      po::value<std::string>(&external_evaluation_mode)->default_value(external_evaluation_mode),
      "Evaluation-mode name written to the PR CSV for --external-detections-csv")(
      "pr-external-threshold-min",
      po::value<double>(&pr_external_threshold_minimum),
      "Minimum score threshold for external detections; defaults to the lowest detection score")(
      "pr-external-threshold-max",
      po::value<double>(&pr_external_threshold_maximum),
      "Maximum score threshold for external detections; defaults to the highest detection score")(
      "verbose", po::bool_switch(&verbose), "Enable verbose TensorRT logging");

  try {
    po::variables_map variables;
    po::store(po::parse_command_line(argc, argv, options), variables);
    if (variables.count("help") != 0) {
      std::cout << options << '\n';
      return 0;
    }
    po::notify(variables);

    if (dataset_names.empty()) {
      throw std::invalid_argument("--datasets must contain at least one dataset name");
    }
    if (n_skip == 0) {
      throw std::invalid_argument("--n-skip must be positive");
    }
    if (adaptseq_neighbor_window == 0) {
      throw std::invalid_argument("--adaptseq-kk must be positive");
    }
    if (pr_best_match_per_robot && pr_curve_csv.empty() && jist_refinement_candidates_csv.empty()) {
      throw std::invalid_argument("--pr-best-match-per-robot needs --pr-curve-csv or --jist-refinement-candidates-csv");
    }
    if (rank_before_exclusion && jist_refinement_candidates_csv.empty()) {
      throw std::invalid_argument("--jist-rank-before-exclusion needs --jist-refinement-candidates-csv");
    }
    if (pr_causal && !pr_best_match_per_robot) {
      throw std::invalid_argument("--pr-causal needs --pr-best-match-per-robot");
    }
    if (n_seq == 0 && pr_curve_csv.empty()) {
      throw std::invalid_argument("--n-seq=0 is the framewise MixVPR PR reference and requires --pr-curve-csv");
    }
    if (pose_max_dt < 0.0 || positive_distance < 0.0 || positive_yaw_degrees < 0.0 || positive_yaw_degrees > 180.0 ||
        min_time_separation < 0.0 || gt_sample_period <= 0.0 || temporal_match_tolerance < 0.0) {
      throw std::invalid_argument("Pose, distance, sampling, and temporal thresholds are invalid");
    }
    if (recall_tolerance < 0.0) {
      throw std::invalid_argument("--recall-tolerance must be non-negative");
    }
    if (recall_tolerance == 0.0) {
      recall_tolerance = gt_sample_period;
    }
    if (temporal_match_tolerance < gt_sample_period) {
      throw std::invalid_argument("--temporal-match-tolerance must be at least --gt-sample-period");
    }
    if (jist_threshold < -1.0 || jist_threshold > 1.0 || mixvpr_threshold < -1.0 || mixvpr_threshold > 1.0 ||
        salad_threshold < -1.0 || salad_threshold > 1.0) {
      throw std::invalid_argument("Cosine-similarity thresholds must be in [-1, 1]");
    }
    if (verification_params.xfeat_top_k <= 0 || verification_params.minimum_matches < 8 ||
        verification_params.minimum_inliers < 8 || verification_params.minimum_inlier_ratio < 0.0 ||
        verification_params.minimum_inlier_ratio > 1.0 || verification_params.ransac_reprojection_threshold <= 0.0 ||
        verification_params.ransac_confidence <= 0.0 || verification_params.ransac_confidence >= 1.0 ||
        verification_params.ransac_max_iterations <= 0) {
      throw std::invalid_argument("XFeat/LightGlue/RANSAC verification parameters are invalid");
    }
    if (pr_threshold_count < 2 || pr_jist_threshold_minimum < -1.0 || pr_jist_threshold_maximum > 1.0 ||
        pr_jist_threshold_minimum >= pr_jist_threshold_maximum || pr_mixvpr_threshold_minimum < -1.0 ||
        pr_mixvpr_threshold_maximum > 1.0 || pr_mixvpr_threshold_minimum >= pr_mixvpr_threshold_maximum ||
        pr_salad_threshold_minimum < -1.0 || pr_salad_threshold_maximum > 1.0 ||
        pr_salad_threshold_minimum >= pr_salad_threshold_maximum || pr_casevpr_threshold_minimum < -1.0 ||
        pr_casevpr_threshold_maximum > 1.0 || pr_casevpr_threshold_minimum >= pr_casevpr_threshold_maximum) {
      throw std::invalid_argument("Precision-recall threshold sweep parameters are invalid");
    }
    const bool casevpr_enabled = !casevpr_backbone_engine_path.empty() || !casevpr_encoder_engine_path.empty();
    if (casevpr_enabled) {
      if (casevpr_backbone_engine_path.empty() || casevpr_encoder_engine_path.empty()) {
        throw std::invalid_argument("CaseVPR needs both --casevpr-backbone-engine and --casevpr-encoder-engine");
      }
      if (pr_curve_csv.empty() || n_seq == 0) {
        throw std::invalid_argument("CaseVPR is only evaluated in the grouped PR sweep (--pr-curve-csv, --n-seq > 0)");
      }
    }

    std::vector<Dataset> datasets;
    datasets.reserve(dataset_names.size());
    for (const std::string& name : dataset_names) {
      Dataset dataset;
      dataset.name = name;
      dataset.image_dir = dataset_root / (name + "_images") / "camera_left_image_raw";
      dataset.pose_path = dataset_root / (name + ".txt");
      dataset.poses = readPoses(dataset.pose_path);
      datasets.push_back(std::move(dataset));
    }

    // Ground truth is deliberately extracted before models or method detections are created.
    std::vector<std::vector<Pose>> sampled_trajectories;
    sampled_trajectories.reserve(datasets.size());
    for (const Dataset& dataset : datasets) {
      sampled_trajectories.push_back(sampleTrajectory(dataset.poses, gt_sample_period));
    }
    const double positive_yaw_difference = positive_yaw_degrees * std::acos(-1.0) / 180.0;
    const std::vector<GroundTruthLoop> ground_truth_loops =
        extractGroundTruthLoops(sampled_trajectories, positive_distance, positive_yaw_difference, min_time_separation);
    writeGroundTruthLoopsCsv(gt_loops_csv, ground_truth_loops, datasets);

    size_t query_loops_with_self_references = 0;
    size_t query_loops_with_cross_references = 0;
    uint64_t self_references = 0;
    uint64_t cross_references = 0;
    for (const GroundTruthLoop& loop : ground_truth_loops) {
      bool has_self_reference = false;
      bool has_cross_reference = false;
      for (const GroundTruthReference& reference : loop.references) {
        if (reference.dataset == loop.query_dataset) {
          ++self_references;
          has_self_reference = true;
        } else {
          ++cross_references;
          has_cross_reference = true;
        }
      }
      query_loops_with_self_references += has_self_reference;
      query_loops_with_cross_references += has_cross_reference;
    }
    std::cout << "Method-independent GT radius search\n"
              << "  Datasets:             " << datasets.size() << '\n'
              << "  GT query sampling:    " << gt_sample_period << " s\n"
              << "  Recall window:        +/-" << recall_tolerance << " s at both loop endpoints\n"
              << "  Positive radius:      " << positive_distance << " m\n"
              << "  Positive yaw error:   " << positive_yaw_degrees << " deg\n"
              << "  Same-run exclusion:   " << min_time_separation << " s\n"
              << "  GT loop queries:      " << ground_truth_loops.size() << '\n'
              << "  Queries with self refs:  " << query_loops_with_self_references << '\n'
              << "  Queries with cross refs: " << query_loops_with_cross_references << '\n'
              << "  Positive references: " << self_references + cross_references << " (" << self_references << " self, "
              << cross_references << " cross-run)\n"
              << "  Temporal-any window:  +/-" << temporal_match_tolerance << " s at both loop endpoints\n";
    if (!gt_loops_csv.empty()) {
      std::cout << "  GT-loop CSV:          " << gt_loops_csv << '\n';
    }
    std::cout << '\n';
    if (ground_truth_loops.empty()) {
      throw std::runtime_error("No GT loop queries were found; adjust --positive-distance or GT settings");
    }

    if (!external_detections_csv.empty()) {
      if (pr_curve_csv.empty()) {
        throw std::invalid_argument("--external-detections-csv requires --pr-curve-csv");
      }
      const RetrievalResult external = readExternalDetections(external_detections_csv,
                                                              datasets,
                                                              pose_max_dt,
                                                              positive_distance,
                                                              positive_yaw_difference,
                                                              min_time_separation);
      if (external.detections.empty()) {
        throw std::runtime_error("External detections CSV has no detections: " + external_detections_csv.string());
      }
      double threshold_minimum = pr_external_threshold_minimum;
      double threshold_maximum = pr_external_threshold_maximum;
      const auto [lowest, highest] = std::minmax_element(
          external.detections.begin(), external.detections.end(), [](const Detection& lhs, const Detection& rhs) {
            return lhs.retrieval_score < rhs.retrieval_score;
          });
      if (!std::isfinite(threshold_minimum)) {
        threshold_minimum = lowest->retrieval_score;
      }
      if (!std::isfinite(threshold_maximum)) {
        threshold_maximum = highest->retrieval_score;
      }
      if (!(threshold_minimum < threshold_maximum)) {
        throw std::invalid_argument("External PR threshold range is empty");
      }
      const auto correct = std::count_if(external.detections.begin(),
                                         external.detections.end(),
                                         [](const Detection& detection) { return detection.selected_frame_positive; });
      if (!pr_curve_csv.parent_path().empty()) {
        fs::create_directories(pr_curve_csv.parent_path());
      }
      std::ofstream output(pr_curve_csv);
      if (!output) {
        throw std::runtime_error("Failed to open precision-recall CSV: " + pr_curve_csv.string());
      }
      writePrecisionRecallCurveHeader(output);
      writePrecisionRecallCurveRows(output,
                                    external_method,
                                    external_evaluation_mode,
                                    "off",
                                    n_seq,
                                    external,
                                    ground_truth_loops,
                                    recall_tolerance,
                                    threshold_minimum,
                                    threshold_maximum,
                                    pr_threshold_count);
      std::cout << "External detections (" << external_method << ", " << external_evaluation_mode << ")\n"
                << "  Source:            " << external_detections_csv << '\n'
                << "  Detections:        " << external.detections.size() << " (" << correct
                << " pass the pose/temporal rules)\n"
                << "  Score range:       " << lowest->retrieval_score << " -> " << highest->retrieval_score << '\n'
                << "  Thresholds:        " << threshold_maximum << " -> " << threshold_minimum << ", "
                << pr_threshold_count << " points\n"
                << "  Wrote PR CSV:      " << pr_curve_csv << '\n';
      return 0;
    }

    std::vector<Sequence> sequences;
    size_t source_image_count = 0;
    double maximum_pose_dt = 0.0;
    std::vector<double> dataset_start_times(datasets.size(), 0.0);
    std::cout << "Image datasets and method inputs\n";
    for (size_t dataset_index = 0; dataset_index < datasets.size(); ++dataset_index) {
      const Dataset& dataset = datasets[dataset_index];
      const std::vector<fs::path> images = listImages(dataset.image_dir);
      source_image_count += images.size();
      if (!images.empty()) {
        dataset_start_times[dataset_index] = imageTimestampSeconds(images.front());
      }
      const size_t logical_group_size = n_seq == 0 ? 1 : n_seq;
      size_t skipped_images = 0;
      std::vector<Sequence> dataset_sequences = makeSequences(images,
                                                              dataset.poses,
                                                              dataset_index,
                                                              n_skip,
                                                              logical_group_size,
                                                              max_sequences,
                                                              pose_max_dt,
                                                              skip_unposed_images,
                                                              &skipped_images);
      for (const Sequence& sequence : dataset_sequences) {
        for (const double pose_dt : sequence.frame_pose_dts) {
          maximum_pose_dt = std::max(maximum_pose_dt, std::abs(pose_dt));
        }
      }
      std::cout << "  " << std::left << std::setw(12) << dataset.name << std::right << std::setw(7) << images.size()
                << " images";
      if (skip_unposed_images) {
        std::cout << " (skipped " << skipped_images << " without nearby GT)";
      }
      std::cout << " -> " << dataset_sequences.size() << " groups\n";
      sequences.insert(sequences.end(),
                       std::make_move_iterator(dataset_sequences.begin()),
                       std::make_move_iterator(dataset_sequences.end()));
    }
    if (sequences.size() < 2) {
      throw std::runtime_error("Fewer than two complete sequences are available for comparison");
    }
    CandidateRule candidate_rule;
    candidate_rule.best_match_per_robot = pr_best_match_per_robot;
    if (pr_causal) {
      candidate_rule.arrival.reserve(sequences.size());
      for (const Sequence& sequence : sequences) {
        candidate_rule.arrival.push_back(sequence.timestamp - dataset_start_times[sequence.dataset_index]);
      }
    }

    std::cout << "  Total:        " << source_image_count << " images -> " << sequences.size()
              << (n_seq == 0 ? " framewise samples\n" : " groups\n") << "  Sampling:     keep every " << n_skip
              << "-th image";
    if (n_seq == 0) {
      std::cout << "; n_seq=0 uses every retained image independently\n";
    } else {
      std::cout << ", then non-overlapping n_seq=" << n_seq << '\n';
    }
    std::cout << "  Max pose |dt|: " << std::fixed << std::setprecision(6) << maximum_pose_dt << " s\n\n";

    if (!fs::is_regular_file(mixvpr_engine_path)) {
      throw std::runtime_error("MixVPR TensorRT engine is not readable: " + mixvpr_engine_path.string());
    }
    if (n_seq != 0 && !fs::is_regular_file(jist_engine_path)) {
      throw std::runtime_error("JIST TensorRT engine is not readable: " + jist_engine_path.string());
    }
    if (n_seq != 0 && !fs::is_regular_file(salad_engine_path)) {
      throw std::runtime_error("SALAD TensorRT engine is not readable: " + salad_engine_path.string());
    }

    if (n_seq == 0) {
      xfeat::MixVPRTRT::Params mixvpr_params;
      mixvpr_params.model_path = mixvpr_engine_path.string();
      mixvpr_params.verbose = verbose;
      xfeat::MixVPRTRT mixvpr(mixvpr_params);
      if (mixvpr.get_descriptor_dim() != 512) {
        throw std::runtime_error("MixVPR engine must have a 512-D output; loaded engine reports " +
                                 std::to_string(mixvpr.get_descriptor_dim()));
      }

      cv::Mat mixvpr_descriptors(static_cast<int>(sequences.size()), mixvpr.get_descriptor_dim(), CV_32F);
      double mixvpr_inference_ms = 0.0;
      std::cout << "TensorRT framewise MixVPR inference (FP16 engine with FP32 I/O)\n"
                << "  Extracting " << sequences.size() << " every-n_skip frame descriptors...\n";
      for (size_t index = 0; index < sequences.size(); ++index) {
        const fs::path& image_path = sequences[index].images.back();
        cv::Mat image = cv::imread(image_path.string(), cv::IMREAD_COLOR);
        if (image.empty()) {
          throw std::runtime_error("Failed to read image: " + image_path.string());
        }
        const auto start = std::chrono::steady_clock::now();
        cv::Mat descriptor = mixvpr.infer(image);
        mixvpr_inference_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        descriptor.copyTo(mixvpr_descriptors.row(static_cast<int>(index)));
        if ((index + 1) % 250 == 0 || index + 1 == sequences.size()) {
          std::cout << "    " << (index + 1) << " / " << sequences.size() << '\n';
        }
      }

      const RetrievalResult mixvpr_framewise = keepBestMatchPerRobot(retrieveMethod(mixvpr_descriptors,
                                                                                    sequences,
                                                                                    pr_mixvpr_threshold_minimum,
                                                                                    positive_distance,
                                                                                    positive_yaw_difference,
                                                                                    min_time_separation),
                                                                     candidate_rule);
      RetrievalResult mixvpr_output;
      std::string verification_stage = "off";
      std::cout << "\nFramewise MixVPR precision-recall reference\n"
                << "  Thresholds:       " << pr_mixvpr_threshold_maximum << " -> " << pr_mixvpr_threshold_minimum
                << '\n'
                << "  Points:           " << pr_threshold_count << '\n'
                << "  Candidates:       "
                << (pr_best_match_per_robot ? (pr_causal ? "best match per query and robot among earlier images "
                                                         "(causal)"
                                                       : "best match per query and robot")
                                            : "every pair above the threshold")
                << '\n'
                << "  Base detections:  " << mixvpr_framewise.detections.size() << '\n';
      if (!pr_detections_csv.empty()) {
        writeDetectionsCsv(pr_detections_csv, datasets, {{"MixVPR", "every-frame", &mixvpr_framewise}});
        std::cout << "  Wrote detections: " << pr_detections_csv << '\n';
      }

      if (pr_verification_enabled) {
        if (!fs::is_regular_file(xfeat_engine_path)) {
          throw std::runtime_error("XFeat TensorRT engine is not readable: " + xfeat_engine_path.string());
        }
        if (!fs::is_regular_file(lighterglue_engine_path)) {
          throw std::runtime_error("LighterGlue TensorRT engine is not readable: " + lighterglue_engine_path.string());
        }
        xfeat::XFeatTRT::Params xfeat_params;
        xfeat_params.engine_path = xfeat_engine_path.string();
        xfeat_params.nkpts = verification_params.xfeat_top_k;
        xfeat_params.verbose = verbose;
        xfeat::XFeatTRT xfeat_extractor(xfeat_params);
        xfeat::LighterGlueTRT lighterglue(lighterglue_engine_path.string(), verbose);
        GeometricVerifier verifier(xfeat_extractor, lighterglue, verification_params);
        mixvpr_output = verifier.filter(mixvpr_framewise);
        const VerificationStats& stats = verifier.stats();
        const double verification_ms = stats.feature_extraction_ms + stats.lighterglue_ms + stats.ransac_ms;
        verification_stage = "verified";
        std::cout << "  Verified detections: " << mixvpr_output.detections.size() << '\n'
                  << "  Verification work: requested=" << stats.requested_pairs << ", unique=" << stats.unique_pairs
                  << ", pair-cache-hits=" << stats.pair_cache_hits << ", XFeat-images=" << stats.feature_extractions
                  << ", timed-ms=" << verification_ms << '\n';
      } else {
        mixvpr_output = mixvpr_framewise;
        std::cout << "  Verification: OFF (XFeat/LightGlue engines were not loaded)\n";
      }

      const RetrievalResult empty_retrieval;
      writePrecisionRecallCurveCsv(pr_curve_csv,
                                   n_seq,
                                   ground_truth_loops,
                                   recall_tolerance,
                                   temporal_match_tolerance,
                                   empty_retrieval,
                                   empty_retrieval,
                                   empty_retrieval,
                                   mixvpr_output,
                                   empty_retrieval,
                                   pr_jist_threshold_minimum,
                                   pr_jist_threshold_maximum,
                                   pr_mixvpr_threshold_minimum,
                                   pr_mixvpr_threshold_maximum,
                                   pr_salad_threshold_minimum,
                                   pr_salad_threshold_maximum,
                                   pr_threshold_count,
                                   verification_stage);
      std::cout << "  Inference:        " << mixvpr_inference_ms << " ms\n"
                << "  Wrote PR CSV:     " << pr_curve_csv << '\n';
      return 0;
    }

    xfeat::JistTRT::Params jist_params;
    jist_params.model_path = jist_engine_path.string();
    jist_params.verbose = verbose;
    xfeat::JistTRT jist(jist_params);
    const size_t jist_input_frames = static_cast<size_t>(jist.get_seq_length());
    if (n_seq < jist_input_frames) {
      throw std::runtime_error("--n-seq=" + std::to_string(n_seq) + " is smaller than the JIST engine input length " +
                               std::to_string(jist_input_frames));
    }
    if (jist.get_descriptor_dim() != 512) {
      throw std::runtime_error("JIST engine must have a 512-D output; loaded engine reports " +
                               std::to_string(jist.get_descriptor_dim()));
    }
    if (!jist.has_frame_descriptors()) {
      throw std::runtime_error("JIST engine must expose normalized [sequence, 512] frame descriptors");
    }

    // A candidate export without metric outputs is a lightweight qualitative
    // probe: only JIST is needed, so avoid loading and running the baselines.
    if (!jist_refinement_candidates_csv.empty() && pr_curve_csv.empty() && metrics_csv.empty()) {
      cv::Mat jist_descriptors(static_cast<int>(sequences.size()), jist.get_descriptor_dim(), CV_32F);
      cv::Mat jist_frame_descriptors(
          static_cast<int>(sequences.size() * jist_input_frames), jist.get_descriptor_dim(), CV_32F);
      std::cout << "JIST-only TensorRT refinement probe\n"
                << "  JIST: " << jist_input_frames << " uniformly spaced images across each logical group\n"
                << "  Extracting " << sequences.size() << " descriptor sets...\n";
      for (size_t index = 0; index < sequences.size(); ++index) {
        const std::vector<cv::Mat> images = loadJistImages(sequences[index], jist_input_frames);
        const xfeat::JistTRT::InferenceResult result = jist.infer_with_frame_descriptors(images);
        result.sequence_descriptor.copyTo(jist_descriptors.row(static_cast<int>(index)));
        const int first_frame_row = static_cast<int>(index * jist_input_frames);
        result.frame_descriptors.copyTo(
            jist_frame_descriptors.rowRange(first_frame_row, first_frame_row + static_cast<int>(jist_input_frames)));
        if ((index + 1) % 50 == 0 || index + 1 == sequences.size()) {
          std::cout << "    " << (index + 1) << " / " << sequences.size() << '\n';
        }
      }
      writeJistRefinementCandidatesCsv(jist_refinement_candidates_csv,
                                       jist_descriptors,
                                       jist_frame_descriptors,
                                       sequences,
                                       datasets,
                                       jist_input_frames,
                                       jist_threshold,
                                       positive_distance,
                                       positive_yaw_difference,
                                       min_time_separation,
                                       candidate_rule,
                                       rank_before_exclusion);
      std::cout << "  Wrote JIST refinement candidates: " << jist_refinement_candidates_csv << '\n';
      return 0;
    }

    xfeat::MixVPRTRT::Params mixvpr_params;
    mixvpr_params.model_path = mixvpr_engine_path.string();
    mixvpr_params.verbose = verbose;
    xfeat::MixVPRTRT mixvpr(mixvpr_params);
    if (mixvpr.get_descriptor_dim() != 512) {
      throw std::runtime_error("MixVPR engine must have a 512-D output; loaded engine reports " +
                               std::to_string(mixvpr.get_descriptor_dim()));
    }

    xfeat::SaladTRT::Params salad_params;
    salad_params.model_path = salad_engine_path.string();
    salad_params.verbose = verbose;
    xfeat::SaladTRT salad(salad_params);
    if (salad.get_descriptor_dim() != 544) {
      throw std::runtime_error("Compact SALAD engine must have a 544-D output; loaded engine reports " +
                               std::to_string(salad.get_descriptor_dim()));
    }

    cv::Mat jist_descriptors(static_cast<int>(sequences.size()), jist.get_descriptor_dim(), CV_32F);
    cv::Mat jist_frame_descriptors(
        static_cast<int>(sequences.size() * jist_input_frames), jist.get_descriptor_dim(), CV_32F);
    cv::Mat mixvpr_descriptors(static_cast<int>(sequences.size()), mixvpr.get_descriptor_dim(), CV_32F);
    cv::Mat salad_descriptors(static_cast<int>(sequences.size()), salad.get_descriptor_dim(), CV_32F);

    // Optional CaseNet: one run per group on the same images as JIST, so that its
    // descriptors can go through JIST's retrieval and refinements.
    std::unique_ptr<xfeat::CaseVprTRT> casevpr;
    cv::Mat casevpr_descriptors;
    cv::Mat casevpr_frame_descriptors;
    double casevpr_inference_ms = 0.0;
    if (casevpr_enabled) {
      xfeat::CaseVprTRT::Params casevpr_params;
      casevpr_params.model_path = casevpr_backbone_engine_path.string();
      casevpr_params.encoder_model_path = casevpr_encoder_engine_path.string();
      casevpr_params.verbose = verbose;
      casevpr = std::make_unique<xfeat::CaseVprTRT>(casevpr_params);
      if (static_cast<size_t>(casevpr->get_seq_length()) != jist_input_frames) {
        throw std::runtime_error("The CaseVPR encoder window must equal the JIST input length");
      }
      casevpr_descriptors.create(static_cast<int>(sequences.size()), casevpr->get_descriptor_dim(), CV_32F);
      casevpr_frame_descriptors.create(
          static_cast<int>(sequences.size() * jist_input_frames), casevpr->get_descriptor_dim(), CV_32F);
    }
    double jist_inference_ms = 0.0;
    double mixvpr_inference_ms = 0.0;
    double salad_inference_ms = 0.0;

    std::cout << "TensorRT inference (FP16 engines with FP32 I/O)\n"
              << "  JIST:   " << jist_input_frames << " uniformly spaced images across each logical group\n"
              << "  MixVPR: final image of the same logical group\n"
              << "  SALAD:  final image of the same logical group\n"
              << (casevpr ? "  CaseVPR: the JIST images of the same logical group, one CaseNet run\n" : "")
              << "  Extracting " << sequences.size() << " descriptor sets...\n";
    for (size_t index = 0; index < sequences.size(); ++index) {
      const std::vector<cv::Mat> images = loadJistImages(sequences[index], jist_input_frames);

      auto start = std::chrono::steady_clock::now();
      xfeat::JistTRT::InferenceResult jist_result = jist.infer_with_frame_descriptors(images);
      jist_inference_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
      jist_result.sequence_descriptor.copyTo(jist_descriptors.row(static_cast<int>(index)));
      const int first_frame_row = static_cast<int>(index * jist_input_frames);
      jist_result.frame_descriptors.copyTo(
          jist_frame_descriptors.rowRange(first_frame_row, first_frame_row + static_cast<int>(jist_input_frames)));

      start = std::chrono::steady_clock::now();
      cv::Mat mixvpr_descriptor = mixvpr.infer(images.back());
      mixvpr_inference_ms +=
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
      mixvpr_descriptor.copyTo(mixvpr_descriptors.row(static_cast<int>(index)));

      start = std::chrono::steady_clock::now();
      cv::Mat salad_descriptor = salad.infer(images.back());
      salad_inference_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
      salad_descriptor.copyTo(salad_descriptors.row(static_cast<int>(index)));

      if (casevpr) {
        start = std::chrono::steady_clock::now();
        const xfeat::CaseVprTRT::InferenceResult casevpr_result = casevpr->infer_with_frame_descriptors(images);
        casevpr_inference_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        casevpr_result.sequence_descriptor.copyTo(casevpr_descriptors.row(static_cast<int>(index)));
        casevpr_result.frame_descriptors.copyTo(
            casevpr_frame_descriptors.rowRange(first_frame_row, first_frame_row + static_cast<int>(jist_input_frames)));
      }

      if ((index + 1) % 50 == 0 || index + 1 == sequences.size()) {
        std::cout << "    " << (index + 1) << " / " << sequences.size() << '\n';
      }
    }

    writeJistRefinementCandidatesCsv(jist_refinement_candidates_csv,
                                     jist_descriptors,
                                     jist_frame_descriptors,
                                     sequences,
                                     datasets,
                                     jist_input_frames,
                                     jist_threshold,
                                     positive_distance,
                                     positive_yaw_difference,
                                     min_time_separation,
                                     candidate_rule,
                                     rank_before_exclusion);
    if (!jist_refinement_candidates_csv.empty()) {
      std::cout << "  Wrote JIST refinement candidates: " << jist_refinement_candidates_csv << '\n';
    }

    if (!pr_curve_csv.empty()) {
      std::cout << "\nPrecision-recall sweep (verification " << (pr_verification_enabled ? "enabled" : "off") << ")\n"
                << "  JIST thresholds:   " << pr_jist_threshold_maximum << " -> " << pr_jist_threshold_minimum << '\n'
                << "  MixVPR thresholds: " << pr_mixvpr_threshold_maximum << " -> " << pr_mixvpr_threshold_minimum
                << '\n'
                << "  SALAD thresholds:  " << pr_salad_threshold_maximum << " -> " << pr_salad_threshold_minimum << '\n'
                << "  Points per curve:  " << pr_threshold_count << '\n'
                << "  Candidates:        "
                << (pr_best_match_per_robot ? (pr_causal ? "best match per query and robot among earlier groups "
                                                         "(causal SLAM loop-closure rule)"
                                                       : "best match per query and robot (SLAM loop-closure rule)")
                                            : "every pair above the threshold")
                << '\n';
      const RetrievalResult jist_last_pr = keepBestMatchPerRobot(retrieveMethod(jist_descriptors,
                                                                                sequences,
                                                                                pr_jist_threshold_minimum,
                                                                                positive_distance,
                                                                                positive_yaw_difference,
                                                                                min_time_separation),
                                                                 candidate_rule);
      const RetrievalResult jist_frame_argmax_pr =
          keepBestMatchPerRobot(retrieveFrameRefinedJist(jist_descriptors,
                                                         jist_frame_descriptors,
                                                         sequences,
                                                         jist_input_frames,
                                                         pr_jist_threshold_minimum,
                                                         positive_distance,
                                                         positive_yaw_difference,
                                                         min_time_separation),
                                candidate_rule);
      const RetrievalResult jist_adaptseq_pr =
          keepBestMatchPerRobot(retrieveAdaptSeqRefinedJist(jist_descriptors,
                                                            jist_frame_descriptors,
                                                            sequences,
                                                            jist_input_frames,
                                                            adaptseq_neighbor_window,
                                                            pr_jist_threshold_minimum,
                                                            positive_distance,
                                                            positive_yaw_difference,
                                                            min_time_separation),
                                candidate_rule);
      const RetrievalResult mixvpr_last_pr = keepBestMatchPerRobot(retrieveMethod(mixvpr_descriptors,
                                                                                  sequences,
                                                                                  pr_mixvpr_threshold_minimum,
                                                                                  positive_distance,
                                                                                  positive_yaw_difference,
                                                                                  min_time_separation),
                                                                   candidate_rule);
      const RetrievalResult salad_last_pr = keepBestMatchPerRobot(retrieveMethod(salad_descriptors,
                                                                                 sequences,
                                                                                 pr_salad_threshold_minimum,
                                                                                 positive_distance,
                                                                                 positive_yaw_difference,
                                                                                 min_time_separation),
                                                                  candidate_rule);
      // CaseVPR descriptors through JIST's retrieval and refinements.
      RetrievalResult casevpr_last_pr;
      RetrievalResult casevpr_frame_argmax_pr;
      RetrievalResult casevpr_adaptseq_pr;
      if (casevpr) {
        std::cout << "  CaseVPR thresholds: " << pr_casevpr_threshold_maximum << " -> " << pr_casevpr_threshold_minimum
                  << '\n';
        casevpr_last_pr = keepBestMatchPerRobot(retrieveMethod(casevpr_descriptors,
                                                               sequences,
                                                               pr_casevpr_threshold_minimum,
                                                               positive_distance,
                                                               positive_yaw_difference,
                                                               min_time_separation),
                                                candidate_rule);
        casevpr_frame_argmax_pr = keepBestMatchPerRobot(retrieveFrameRefinedJist(casevpr_descriptors,
                                                                                 casevpr_frame_descriptors,
                                                                                 sequences,
                                                                                 jist_input_frames,
                                                                                 pr_casevpr_threshold_minimum,
                                                                                 positive_distance,
                                                                                 positive_yaw_difference,
                                                                                 min_time_separation),
                                                        candidate_rule);
        casevpr_adaptseq_pr = keepBestMatchPerRobot(retrieveAdaptSeqRefinedJist(casevpr_descriptors,
                                                                                casevpr_frame_descriptors,
                                                                                sequences,
                                                                                jist_input_frames,
                                                                                adaptseq_neighbor_window,
                                                                                pr_casevpr_threshold_minimum,
                                                                                positive_distance,
                                                                                positive_yaw_difference,
                                                                                min_time_separation),
                                                    candidate_rule);
        std::cout << "  Base CaseVPR detections: last=" << casevpr_last_pr.detections.size()
                  << ", frame-argmax=" << casevpr_frame_argmax_pr.detections.size()
                  << ", AdaptSeq-V2=" << casevpr_adaptseq_pr.detections.size() << " (CaseNet "
                  << casevpr_inference_ms / sequences.size() << " ms/group)\n";
      }
      if (!pr_detections_csv.empty()) {
        std::vector<std::tuple<std::string, std::string, const RetrievalResult*>> dumped = {
            {"JIST", "last-frame", &jist_last_pr},
            {"JIST", "frame-argmax", &jist_frame_argmax_pr},
            {"JIST", "adaptseq-v2", &jist_adaptseq_pr},
            {"MixVPR", "last-frame", &mixvpr_last_pr},
            {"SALAD", "last-frame", &salad_last_pr}};
        if (casevpr) {
          dumped.insert(dumped.end(),
                        {{"CaseVPR", "last-frame", &casevpr_last_pr},
                         {"CaseVPR", "frame-argmax", &casevpr_frame_argmax_pr},
                         {"CaseVPR", "adaptseq-v2", &casevpr_adaptseq_pr}});
        }
        writeDetectionsCsv(pr_detections_csv, datasets, dumped);
        std::cout << "  Wrote detections: " << pr_detections_csv << '\n';
      }
      const auto write_casevpr_curves = [&](const RetrievalResult& last,
                                            const RetrievalResult& frame_argmax,
                                            const RetrievalResult& adaptseq,
                                            const std::string& verification_stage) {
        for (const auto& [mode, retrieval] : {std::pair<const char*, const RetrievalResult*>{"last-frame", &last},
                                              {"frame-argmax", &frame_argmax},
                                              {"adaptseq-v2", &adaptseq}}) {
          appendPrecisionRecallCurveRows(pr_curve_csv,
                                         "CaseVPR",
                                         mode,
                                         verification_stage,
                                         n_seq,
                                         *retrieval,
                                         ground_truth_loops,
                                         recall_tolerance,
                                         pr_casevpr_threshold_minimum,
                                         pr_casevpr_threshold_maximum,
                                         pr_threshold_count);
        }
      };
      const auto write_pr_curves = [&](const RetrievalResult& jist_last,
                                       const RetrievalResult& jist_refined,
                                       const RetrievalResult& jist_adaptseq,
                                       const RetrievalResult& mixvpr_last,
                                       const RetrievalResult& salad_last,
                                       const std::string& verification_stage) {
        writePrecisionRecallCurveCsv(pr_curve_csv,
                                     n_seq,
                                     ground_truth_loops,
                                     recall_tolerance,
                                     temporal_match_tolerance,
                                     jist_last,
                                     jist_refined,
                                     jist_adaptseq,
                                     mixvpr_last,
                                     salad_last,
                                     pr_jist_threshold_minimum,
                                     pr_jist_threshold_maximum,
                                     pr_mixvpr_threshold_minimum,
                                     pr_mixvpr_threshold_maximum,
                                     pr_salad_threshold_minimum,
                                     pr_salad_threshold_maximum,
                                     pr_threshold_count,
                                     verification_stage);
      };
      std::cout << "  Base detections: JIST=" << jist_last_pr.detections.size()
                << ", JIST-refined=" << jist_frame_argmax_pr.detections.size()
                << ", JIST-AdaptSeq-V2=" << jist_adaptseq_pr.detections.size()
                << ", MixVPR=" << mixvpr_last_pr.detections.size() << ", SALAD=" << salad_last_pr.detections.size()
                << '\n';

      if (pr_verification_enabled) {
        if (!fs::is_regular_file(xfeat_engine_path)) {
          throw std::runtime_error("XFeat TensorRT engine is not readable: " + xfeat_engine_path.string());
        }
        if (!fs::is_regular_file(lighterglue_engine_path)) {
          throw std::runtime_error("LighterGlue TensorRT engine is not readable: " + lighterglue_engine_path.string());
        }
        xfeat::XFeatTRT::Params xfeat_params;
        xfeat_params.engine_path = xfeat_engine_path.string();
        xfeat_params.nkpts = verification_params.xfeat_top_k;
        xfeat_params.verbose = verbose;
        xfeat::XFeatTRT xfeat_extractor(xfeat_params);
        xfeat::LighterGlueTRT lighterglue(lighterglue_engine_path.string(), verbose);
        GeometricVerifier verifier(xfeat_extractor, lighterglue, verification_params);
        const RetrievalResult jist_last_verified = verifier.filter(jist_last_pr);
        const RetrievalResult jist_frame_argmax_verified = verifier.filter(jist_frame_argmax_pr);
        const RetrievalResult jist_adaptseq_verified = verifier.filter(jist_adaptseq_pr);
        const RetrievalResult mixvpr_last_verified = verifier.filter(mixvpr_last_pr);
        const RetrievalResult salad_last_verified = verifier.filter(salad_last_pr);
        const VerificationStats& stats = verifier.stats();
        write_pr_curves(jist_last_verified,
                        jist_frame_argmax_verified,
                        jist_adaptseq_verified,
                        mixvpr_last_verified,
                        salad_last_verified,
                        "verified");
        if (casevpr) {
          write_casevpr_curves(verifier.filter(casevpr_last_pr),
                               verifier.filter(casevpr_frame_argmax_pr),
                               verifier.filter(casevpr_adaptseq_pr),
                               "verified");
        }
        const double verification_ms = stats.feature_extraction_ms + stats.lighterglue_ms + stats.ransac_ms;
        std::cout << "  Verified detections: JIST=" << jist_last_verified.detections.size()
                  << ", JIST-refined=" << jist_frame_argmax_verified.detections.size()
                  << ", JIST-AdaptSeq-V2=" << jist_adaptseq_verified.detections.size()
                  << ", MixVPR=" << mixvpr_last_verified.detections.size()
                  << ", SALAD=" << salad_last_verified.detections.size() << '\n'
                  << "  Verification work: requested=" << stats.requested_pairs << ", unique=" << stats.unique_pairs
                  << ", pair-cache-hits=" << stats.pair_cache_hits << ", XFeat-images=" << stats.feature_extractions
                  << ", timed-ms=" << verification_ms << '\n';
      } else {
        write_pr_curves(jist_last_pr, jist_frame_argmax_pr, jist_adaptseq_pr, mixvpr_last_pr, salad_last_pr, "off");
        if (casevpr) {
          write_casevpr_curves(casevpr_last_pr, casevpr_frame_argmax_pr, casevpr_adaptseq_pr, "off");
        }
        std::cout << "  Verification: OFF (XFeat/LightGlue engines were not loaded)\n";
      }
      std::cout << "  Wrote PR CSV: " << pr_curve_csv << '\n';
      return 0;
    }

    const RetrievalResult jist_last_retrieval = retrieveMethod(
        jist_descriptors, sequences, jist_threshold, positive_distance, positive_yaw_difference, min_time_separation);
    const RetrievalResult jist_frame_argmax_retrieval = retrieveFrameRefinedJist(jist_descriptors,
                                                                                 jist_frame_descriptors,
                                                                                 sequences,
                                                                                 jist_input_frames,
                                                                                 jist_threshold,
                                                                                 positive_distance,
                                                                                 positive_yaw_difference,
                                                                                 min_time_separation);
    const RetrievalResult jist_adaptseq_retrieval = retrieveAdaptSeqRefinedJist(jist_descriptors,
                                                                                jist_frame_descriptors,
                                                                                sequences,
                                                                                jist_input_frames,
                                                                                adaptseq_neighbor_window,
                                                                                jist_threshold,
                                                                                positive_distance,
                                                                                positive_yaw_difference,
                                                                                min_time_separation);
    const RetrievalResult mixvpr_last_retrieval = retrieveMethod(mixvpr_descriptors,
                                                                 sequences,
                                                                 mixvpr_threshold,
                                                                 positive_distance,
                                                                 positive_yaw_difference,
                                                                 min_time_separation);
    const RetrievalResult salad_last_retrieval = retrieveMethod(
        salad_descriptors, sequences, salad_threshold, positive_distance, positive_yaw_difference, min_time_separation);

    if (!fs::is_regular_file(xfeat_engine_path)) {
      throw std::runtime_error("XFeat TensorRT engine is not readable: " + xfeat_engine_path.string());
    }
    if (!fs::is_regular_file(lighterglue_engine_path)) {
      throw std::runtime_error("LighterGlue TensorRT engine is not readable: " + lighterglue_engine_path.string());
    }

    xfeat::XFeatTRT::Params xfeat_params;
    xfeat_params.engine_path = xfeat_engine_path.string();
    xfeat_params.nkpts = verification_params.xfeat_top_k;
    xfeat_params.verbose = verbose;
    xfeat::XFeatTRT xfeat_extractor(xfeat_params);
    xfeat::LighterGlueTRT lighterglue(lighterglue_engine_path.string(), verbose);
    GeometricVerifier verifier(xfeat_extractor, lighterglue, verification_params);

    std::cout << "\nXFeat + LightGlue + fundamental-matrix RANSAC verification\n"
              << "  XFeat top-k:          " << verification_params.xfeat_top_k << '\n'
              << "  Minimum matches:     " << verification_params.minimum_matches << '\n'
              << "  Minimum inliers:     " << verification_params.minimum_inliers << '\n'
              << "  Minimum inlier ratio: " << verification_params.minimum_inlier_ratio << '\n'
              << "  RANSAC threshold:    " << verification_params.ransac_reprojection_threshold << " px\n";
    const RetrievalResult jist_last_verified = verifier.filter(jist_last_retrieval);
    const RetrievalResult jist_frame_argmax_verified = verifier.filter(jist_frame_argmax_retrieval);
    const RetrievalResult jist_adaptseq_verified = verifier.filter(jist_adaptseq_retrieval);
    const RetrievalResult mixvpr_last_verified = verifier.filter(mixvpr_last_retrieval);
    const RetrievalResult salad_last_verified = verifier.filter(salad_last_retrieval);
    const VerificationStats& verification_stats = verifier.stats();

    const auto evaluate = [&](const RetrievalResult& retrieval, EvaluationMode mode) {
      return evaluateDetections(retrieval.detections,
                                retrieval.candidate_pairs,
                                ground_truth_loops,
                                recall_tolerance,
                                temporal_match_tolerance,
                                mode);
    };
    const Metrics jist_last_metrics = evaluate(jist_last_retrieval, EvaluationMode::kLastFrame);
    const Metrics jist_last_verified_metrics = evaluate(jist_last_verified, EvaluationMode::kLastFrame);
    const Metrics jist_any_metrics = evaluate(jist_last_retrieval, EvaluationMode::kTemporalAny);
    const Metrics jist_any_verified_metrics = evaluate(jist_last_verified, EvaluationMode::kTemporalAny);
    const Metrics jist_frame_argmax_metrics = evaluate(jist_frame_argmax_retrieval, EvaluationMode::kLastFrame);
    const Metrics jist_frame_argmax_verified_metrics = evaluate(jist_frame_argmax_verified, EvaluationMode::kLastFrame);
    const Metrics jist_adaptseq_metrics = evaluate(jist_adaptseq_retrieval, EvaluationMode::kLastFrame);
    const Metrics jist_adaptseq_verified_metrics = evaluate(jist_adaptseq_verified, EvaluationMode::kLastFrame);
    const Metrics mixvpr_last_metrics = evaluate(mixvpr_last_retrieval, EvaluationMode::kLastFrame);
    const Metrics mixvpr_last_verified_metrics = evaluate(mixvpr_last_verified, EvaluationMode::kLastFrame);
    const Metrics salad_last_metrics = evaluate(salad_last_retrieval, EvaluationMode::kLastFrame);
    const Metrics salad_last_verified_metrics = evaluate(salad_last_verified, EvaluationMode::kLastFrame);

    const MetricRates jist_last_rates = rates(jist_last_metrics);
    const MetricRates jist_any_rates = rates(jist_any_metrics);
    if (jist_any_rates.recall + 1e-12 < jist_last_rates.recall ||
        jist_any_rates.precision + 1e-12 < jist_last_rates.precision) {
      throw std::logic_error("Temporal-any JIST metrics must be supersets of last-frame metrics");
    }
    if (jist_last_verified_metrics.predicted_positives > jist_last_metrics.predicted_positives ||
        jist_frame_argmax_verified_metrics.predicted_positives > jist_frame_argmax_metrics.predicted_positives ||
        jist_adaptseq_verified_metrics.predicted_positives > jist_adaptseq_metrics.predicted_positives ||
        mixvpr_last_verified_metrics.predicted_positives > mixvpr_last_metrics.predicted_positives ||
        salad_last_verified_metrics.predicted_positives > salad_last_metrics.predicted_positives) {
      throw std::logic_error("Geometric verification cannot add retrieval detections");
    }

    std::cout << "\nInference time (image loading excluded)\n"
              << "  JIST:   " << std::fixed << std::setprecision(2) << jist_inference_ms << " ms total, "
              << jist_inference_ms / sequences.size() << " ms/group\n"
              << "  MixVPR: " << mixvpr_inference_ms << " ms total, " << mixvpr_inference_ms / sequences.size()
              << " ms/final frame\n"
              << "  SALAD:  " << salad_inference_ms << " ms total, " << salad_inference_ms / sequences.size()
              << " ms/final frame\n\n";

    const double verification_ms =
        verification_stats.feature_extraction_ms + verification_stats.lighterglue_ms + verification_stats.ransac_ms;
    std::cout << "Geometric-verification work (cache shared across variants)\n"
              << "  Requested pairs:     " << verification_stats.requested_pairs << '\n'
              << "  Accepted requests:   " << verification_stats.accepted_requests << '\n'
              << "  Unique pairs:        " << verification_stats.unique_pairs << '\n'
              << "  Pair-cache hits:     " << verification_stats.pair_cache_hits << '\n'
              << "  XFeat images:        " << verification_stats.feature_extractions << '\n'
              << "  Timed model/RANSAC:  " << std::fixed << std::setprecision(2) << verification_ms << " ms (XFeat "
              << verification_stats.feature_extraction_ms << ", LightGlue " << verification_stats.lighterglue_ms
              << ", RANSAC " << verification_stats.ransac_ms << ")\n\n";

    std::cout << "Fixed-GT sampled-query results\n"
              << std::left << std::setw(18) << "Method / mode" << std::right << std::setw(10) << "Threshold"
              << std::setw(10) << "GT loops" << std::setw(12) << "Recall" << std::setw(12) << "Precision"
              << std::setw(12) << "F1" << std::setw(11) << "GT hit" << std::setw(12) << "Correct det" << std::setw(10)
              << "FP" << '\n';
    printMetrics("JIST-last", jist_threshold, jist_last_metrics);
    printMetrics("JIST-last+GV", jist_threshold, jist_last_verified_metrics);
    printMetrics("JIST-any(+/-5s)", jist_threshold, jist_any_metrics);
    printMetrics("JIST-any+GV", jist_threshold, jist_any_verified_metrics);
    printMetrics("JIST-frame-argmax", jist_threshold, jist_frame_argmax_metrics);
    printMetrics("JIST-argmax+GV", jist_threshold, jist_frame_argmax_verified_metrics);
    printMetrics("JIST-AdaptSeq-V2", jist_threshold, jist_adaptseq_metrics);
    printMetrics("JIST-AdaptSeq+GV", jist_threshold, jist_adaptseq_verified_metrics);
    printMetrics("MixVPR-last", mixvpr_threshold, mixvpr_last_metrics);
    printMetrics("MixVPR-last+GV", mixvpr_threshold, mixvpr_last_verified_metrics);
    printMetrics("SALAD-last", salad_threshold, salad_last_metrics);
    printMetrics("SALAD-last+GV", salad_threshold, salad_last_verified_metrics);

    if (!metrics_csv.empty()) {
      writeMetricsCsv(metrics_csv,
                      datasets.size(),
                      n_skip,
                      n_seq,
                      jist_input_frames,
                      sequences.size(),
                      gt_sample_period,
                      temporal_match_tolerance,
                      positive_yaw_degrees,
                      jist_last_metrics,
                      jist_last_verified_metrics,
                      jist_any_metrics,
                      jist_any_verified_metrics,
                      jist_frame_argmax_metrics,
                      jist_frame_argmax_verified_metrics,
                      jist_adaptseq_metrics,
                      jist_adaptseq_verified_metrics,
                      mixvpr_last_metrics,
                      mixvpr_last_verified_metrics,
                      salad_last_metrics,
                      salad_last_verified_metrics,
                      jist_threshold,
                      mixvpr_threshold,
                      salad_threshold,
                      jist_inference_ms,
                      mixvpr_inference_ms,
                      salad_inference_ms,
                      verification_params,
                      verification_stats);
      std::cout << "\nWrote metrics CSV: " << metrics_csv << '\n';
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << '\n';
    return 1;
  }
}
