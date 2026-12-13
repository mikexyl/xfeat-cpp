// Replays SB-SLAM's loop-closure geometric verification offline on recorded keyframes.
//
// Input: the keyframes of SB-SLAM's lcd_dataset.rrd recordings, exported to flat files by
// python/export_lcd_dataset_frames.py (XFeat keypoints, fp16 descriptors, bearing vectors and
// stereo depths, exactly as the loop-closure node receives them), and a CSV of frame pairs.
//
// For every pair it runs the verification of Kimera-Multi-LCD (DistributedLoopClosure +
// LoopClosureDetector::recoverPose with stereo_verification_method opengv_pnp):
//   1. LighterGlue matching of the two keyframes' descriptors (TensorRT engine).
//   2. Monocular 5-point RANSAC on the bearing vectors (OpenGV NISTER), accepted when the
//      inlier fraction reaches --mono-min-inlier-fraction.
//   3. EPnP RANSAC on the mono inliers: the match frame's 3D landmarks against the query
//      frame's bearing vectors ("forward"), or the reverse when the forward model cannot be
//      computed ("backward"). Accepted with at least --pnp-min-inliers.
// Built with OpenGV (-Dopengv_DIR, HAVE_OPENGV), these are the SLAM's own OpenGV calls; without
// it (or with --ransac opencv), OpenCV's 5-point and EPnP solvers approximate them, with the
// angular thresholds converted to the normalized image plane.
//
// The RANSAC stage runs on --threads threads. OpenGV's Epnp::qr_solve keeps its work buffers in
// function-level statics, so concurrent EPnP calls overwrite each other's buffers (wrong
// results, and crashes on large pair sets). Build OpenGV with those two statics declared
// thread_local (src/absolute_pose/modules/Epnp.cpp), or run with --threads 1. Alongside, it runs
// the benchmark's 2D check (fundamental-matrix RANSAC, as in jist_mixvpr_recall_example's
// --verification) on the same LighterGlue matches, so both checks see the same features.
//
// Pairs CSV: a header with query_robot and match_robot (exported robot names) and either
// query_frame/match_frame (VIO keyframe ids) or query_stamp_ns/match_stamp_ns (the nearest
// keyframe within --max-stamp-offset is used). An optional pair_id column is copied through.
#ifdef HAVE_TENSORRT

#include <algorithm>
#include <array>
#include <boost/program_options.hpp>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <atomic>
#include <map>
#include <thread>
#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "xfeat-cpp/lighterglue_trt.h"

#ifdef HAVE_OPENGV
#include <opengv/absolute_pose/CentralAbsoluteAdapter.hpp>
#include <opengv/relative_pose/CentralRelativeAdapter.hpp>
#include <opengv/sac/Ransac.hpp>
#include <opengv/sac_problems/absolute_pose/AbsolutePoseSacProblem.hpp>
#include <opengv/sac_problems/relative_pose/CentralRelativePoseSacProblem.hpp>
#endif

namespace fs = std::filesystem;
namespace po = boost::program_options;

namespace {

struct Keyframe {
  int64_t frame_id = 0;
  int64_t stamp_ns = 0;
  cv::Mat keypoints;    // N x 2 float, pixels
  cv::Mat descriptors;  // N x D float
  std::vector<cv::Vec3d> versors;
  std::vector<cv::Vec3d> landmarks;  // camera frame, zero without depth
  cv::Matx44d T_base_cam;
  bool has_odom = false;
  cv::Matx44d odom_T_body;
};

struct Robot {
  std::string name;
  uint32_t robot_id = 0;
  uint32_t width = 0;
  uint32_t height = 0;
  cv::Matx33d K;
  std::vector<Keyframe> frames;  // sorted by stamp
  std::unordered_map<int64_t, size_t> by_frame_id;
};

template <typename T>
T readValue(std::ifstream& in) {
  T value{};
  in.read(reinterpret_cast<char*>(&value), sizeof(T));
  if (!in) throw std::runtime_error("Truncated LCD frame file");
  return value;
}

template <typename T>
std::vector<T> readArray(std::ifstream& in, size_t count) {
  std::vector<T> values(count);
  if (count > 0) {
    in.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(count * sizeof(T)));
    if (!in) throw std::runtime_error("Truncated LCD frame file");
  }
  return values;
}

cv::Matx44d toMatx44(const std::vector<double>& v) {
  cv::Matx44d m;
  for (int i = 0; i < 16; ++i) m.val[i] = v[static_cast<size_t>(i)];
  return m;
}

Robot loadRobot(const fs::path& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("Cannot open " + path.string());
  char magic[4];
  in.read(magic, 4);
  if (!in || std::memcmp(magic, "LCDF", 4) != 0) throw std::runtime_error(path.string() + " is not an LCDF file");
  const auto version = readValue<uint32_t>(in);
  if (version != 1) throw std::runtime_error(path.string() + ": unsupported LCDF version");
  Robot robot;
  robot.robot_id = readValue<uint32_t>(in);
  const auto frame_count = readValue<uint32_t>(in);
  const auto name_length = readValue<uint32_t>(in);
  robot.name.resize(name_length);
  in.read(robot.name.data(), name_length);
  robot.width = readValue<uint32_t>(in);
  robot.height = readValue<uint32_t>(in);
  const auto K = readArray<double>(in, 9);
  for (int i = 0; i < 9; ++i) robot.K.val[i] = K[static_cast<size_t>(i)];
  robot.frames.reserve(frame_count);
  for (uint32_t f = 0; f < frame_count; ++f) {
    Keyframe frame;
    frame.frame_id = readValue<int64_t>(in);
    frame.stamp_ns = readValue<int64_t>(in);
    const auto n = readValue<uint32_t>(in);
    const auto d = readValue<uint32_t>(in);
    const auto g = readValue<uint32_t>(in);
    const auto keypoints = readArray<float>(in, size_t{n} * 2);
    const auto descriptors = readArray<uint16_t>(in, size_t{n} * d);
    const auto versors = readArray<float>(in, size_t{n} * 3);
    const auto depths = readArray<float>(in, n);
    frame.T_base_cam = toMatx44(readArray<double>(in, 16));
    frame.has_odom = readValue<uint8_t>(in) != 0;
    frame.odom_T_body = toMatx44(readArray<double>(in, 16));
    readArray<float>(in, g);  // place-recognition descriptor, unused here
    frame.keypoints = cv::Mat(static_cast<int>(n), 2, CV_32F);
    std::memcpy(frame.keypoints.data, keypoints.data(), keypoints.size() * sizeof(float));
    cv::Mat half(static_cast<int>(n), static_cast<int>(d), CV_16F);
    if (!descriptors.empty()) std::memcpy(half.data, descriptors.data(), descriptors.size() * sizeof(uint16_t));
    half.convertTo(frame.descriptors, CV_32F);
    frame.versors.resize(n);
    frame.landmarks.resize(n);
    for (uint32_t i = 0; i < n; ++i) {
      const cv::Vec3d v(versors[3 * i], versors[3 * i + 1], versors[3 * i + 2]);
      frame.versors[i] = v;
      // As kimera_multi_lcd::VLCFrame: depth * v / v_z, zero below 1 mm.
      frame.landmarks[i] = depths[i] >= 1e-3f ? cv::Vec3d(v * (depths[i] / v[2])) : cv::Vec3d(0, 0, 0);
    }
    robot.frames.push_back(std::move(frame));
  }
  std::sort(robot.frames.begin(), robot.frames.end(),
            [](const Keyframe& a, const Keyframe& b) { return a.stamp_ns < b.stamp_ns; });
  for (size_t i = 0; i < robot.frames.size(); ++i) robot.by_frame_id[robot.frames[i].frame_id] = i;
  return robot;
}

struct Params {
  bool use_opengv = false;
  double mono_threshold = 1e-4;  // OpenGV: sum over both views of 1 - cos(reprojection angle)
  int mono_max_iterations = 1000;
  double mono_min_inlier_fraction = 0.01;
  double pnp_reprojection_pixels = 3.0;  // ransac_threshold
  double avg_focal_length = 617.0;
  int pnp_max_iterations = 1000;
  int pnp_min_inliers = 10;
  double pnp_min_inlier_fraction = 0.0;
  int f_minimum_matches = 20;
  int f_minimum_inliers = 15;
  double f_minimum_inlier_ratio = 0.25;
  double f_threshold_pixels = 2.0;
  double f_confidence = 0.999;
  int f_max_iterations = 2000;
};

struct Result {
  size_t lg_matches = 0;
  size_t f_inliers = 0;
  bool f_accepted = false;
  size_t mono_inliers = 0;
  bool mono_success = false;
  std::string pnp_direction = "none";
  size_t pnp_points = 0;
  size_t pnp_inliers = 0;
  bool verified = false;
  cv::Matx44d qbody_T_mbody = cv::Matx44d::eye();
  double lg_ms = 0.0;
};

cv::Point2d normalized(const cv::Vec3d& v) { return {v[0] / v[2], v[1] / v[2]}; }

cv::Matx44d fromRt(const cv::Mat& rvec, const cv::Mat& tvec) {
  cv::Mat R;
  cv::Rodrigues(rvec, R);
  cv::Matx44d T = cv::Matx44d::eye();
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) T(r, c) = R.at<double>(r, c);
    T(r, 3) = tvec.at<double>(r);
  }
  return T;
}

cv::Matx44d inverse(const cv::Matx44d& T) {
  cv::Matx44d inv = cv::Matx44d::eye();
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) inv(r, c) = T(c, r);
  }
  for (int r = 0; r < 3; ++r) inv(r, 3) = -(inv(r, 0) * T(0, 3) + inv(r, 1) * T(1, 3) + inv(r, 2) * T(2, 3));
  return inv;
}

class Verifier {
 public:
  Verifier(xfeat::LighterGlueTRT& matcher, Params params, std::array<float, 2> image_size)
      : matcher_(matcher), params_(params), image_size_(image_size) {}

  struct Matches {
    std::vector<int> i_query, i_match;
    double lg_ms = 0.0;
  };

  // LighterGlue on the GPU; call from one thread.
  Matches match(const Keyframe& query, const Keyframe& match) {
    Matches out;
    xfeat::DetectionResult q;
    q.keypoints = query.keypoints;
    q.descriptors = query.descriptors;
    q.scores = cv::Mat::ones(query.keypoints.rows, 1, CV_32F);
    xfeat::DetectionResult m;
    m.keypoints = match.keypoints;
    m.descriptors = match.descriptors;
    m.scores = cv::Mat::ones(match.keypoints.rows, 1, CV_32F);
    if (q.keypoints.empty() || m.keypoints.empty()) return out;
    const auto start = std::chrono::steady_clock::now();
    const auto indices = matcher_.match(q, image_size_, m, image_size_, -1.0f, nullptr);
    out.lg_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    for (size_t qi = 0; qi < indices.size(); ++qi) {
      for (const int mi : indices[qi]) {
        out.i_query.push_back(static_cast<int>(qi));
        out.i_match.push_back(mi);
      }
    }
    return out;
  }

  // 2D check, mono RANSAC and PnP on the matches; thread-safe.
  Result geometry(const Keyframe& query, const Keyframe& match, const Matches& matches) const {
    Result result;
    const std::vector<int>& i_query = matches.i_query;
    const std::vector<int>& i_match = matches.i_match;
    result.lg_ms = matches.lg_ms;
    result.lg_matches = i_query.size();

    // Benchmark 2D check on the same matches (pixel keypoints).
    if (result.lg_matches >= static_cast<size_t>(params_.f_minimum_matches)) {
      std::vector<cv::Point2f> qp, mp;
      for (size_t k = 0; k < i_query.size(); ++k) {
        qp.emplace_back(query.keypoints.at<float>(i_query[k], 0), query.keypoints.at<float>(i_query[k], 1));
        mp.emplace_back(match.keypoints.at<float>(i_match[k], 0), match.keypoints.at<float>(i_match[k], 1));
      }
      cv::Mat mask;
      const cv::Mat F = cv::findFundamentalMat(qp, mp, cv::FM_RANSAC, params_.f_threshold_pixels,
                                               params_.f_confidence, params_.f_max_iterations, mask);
      if (!F.empty() && !mask.empty()) {
        result.f_inliers = static_cast<size_t>(cv::countNonZero(mask));
        result.f_accepted = result.f_inliers >= static_cast<size_t>(params_.f_minimum_inliers) &&
                            static_cast<double>(result.f_inliers) / result.lg_matches >= params_.f_minimum_inlier_ratio;
      }
    }

    if (i_query.size() < 5) return result;
#ifdef HAVE_OPENGV
    if (params_.use_opengv) {
      verifyOpenGV(query, match, i_query, i_match, result);
      return result;
    }
#endif
    verifyOpenCV(query, match, i_query, i_match, result);
    return result;
  }

 private:
  // OpenCV approximation: 5-point RANSAC and EPnP RANSAC on the normalized image plane.
  void verifyOpenCV(const Keyframe& query, const Keyframe& match, const std::vector<int>& i_query,
                    const std::vector<int>& i_match, Result& result) const {
    // Mono 5-point RANSAC on bearing vectors. OpenGV scores (1 - cos a1) + (1 - cos a2); one view's
    // angle at the threshold is acos(1 - t), i.e. tan(.) on the normalized plane.
    std::vector<cv::Point2d> qn, mn;
    for (size_t k = 0; k < i_query.size(); ++k) {
      qn.push_back(normalized(query.versors[static_cast<size_t>(i_query[k])]));
      mn.push_back(normalized(match.versors[static_cast<size_t>(i_match[k])]));
    }
    const double mono_threshold = std::tan(std::acos(1.0 - params_.mono_threshold));
    cv::Mat mono_mask;
    const cv::Mat E = cv::findEssentialMat(qn, mn, cv::Mat::eye(3, 3, CV_64F), cv::RANSAC, 0.99, mono_threshold,
                                           params_.mono_max_iterations, mono_mask);
    if (E.empty() || mono_mask.empty()) return;
    std::vector<int> mono_query, mono_match;
    for (int k = 0; k < mono_mask.rows; ++k) {
      if (mono_mask.at<uint8_t>(k)) {
        mono_query.push_back(i_query[static_cast<size_t>(k)]);
        mono_match.push_back(i_match[static_cast<size_t>(k)]);
      }
    }
    result.mono_inliers = mono_query.size();
    if (static_cast<double>(mono_query.size()) / i_query.size() < params_.mono_min_inlier_fraction) return;
    result.mono_success = true;

    // EPnP RANSAC: forward (match landmarks -> query bearings), backward if the forward
    // problem has fewer than OpenGV's 6-point EPnP sample.
    std::vector<cv::Point3d> fwd_points, bwd_points;
    std::vector<cv::Point2d> fwd_bearings, bwd_bearings;
    for (size_t k = 0; k < mono_query.size(); ++k) {
      const auto& lq = query.landmarks[static_cast<size_t>(mono_query[k])];
      const auto& lm = match.landmarks[static_cast<size_t>(mono_match[k])];
      if (cv::norm(lq) > 1e-3) {
        bwd_points.emplace_back(lq[0], lq[1], lq[2]);
        bwd_bearings.push_back(normalized(match.versors[static_cast<size_t>(mono_match[k])]));
      }
      if (cv::norm(lm) > 1e-3) {
        fwd_points.emplace_back(lm[0], lm[1], lm[2]);
        fwd_bearings.push_back(normalized(query.versors[static_cast<size_t>(mono_query[k])]));
      }
    }
    const double pnp_threshold = std::sqrt(2.0) * params_.pnp_reprojection_pixels / params_.avg_focal_length;
    const bool forward = fwd_points.size() >= 6;
    const auto& points = forward ? fwd_points : bwd_points;
    const auto& bearings = forward ? fwd_bearings : bwd_bearings;
    if (points.size() < 6) return;
    result.pnp_direction = forward ? "forward" : "backward";
    result.pnp_points = points.size();
    cv::Mat rvec, tvec, inliers;
    const bool ok = cv::solvePnPRansac(points, bearings, cv::Mat::eye(3, 3, CV_64F), cv::noArray(), rvec, tvec,
                                       false, params_.pnp_max_iterations, pnp_threshold, 0.99, inliers,
                                       cv::SOLVEPNP_EPNP);
    if (!ok || inliers.empty()) return;
    result.pnp_inliers = static_cast<size_t>(inliers.total());
    if (result.pnp_inliers < static_cast<size_t>(params_.pnp_min_inliers)) return;
    if (static_cast<double>(result.pnp_inliers) / points.size() < params_.pnp_min_inlier_fraction) return;
    result.verified = true;
    // forward: rvec/tvec map match-camera points into the query camera (qcam_T_mcam);
    // backward: they map query-camera points into the match camera (mcam_T_qcam).
    const cv::Matx44d T = fromRt(rvec, tvec);
    const cv::Matx44d qcam_T_mcam = forward ? T : inverse(T);
    result.qbody_T_mbody = query.T_base_cam * qcam_T_mcam * inverse(match.T_base_cam);
  }

#ifdef HAVE_OPENGV
  // Kimera-Multi-LCD's geometricVerificationNister() and recoverPose(), with OpenGV.
  void verifyOpenGV(const Keyframe& query, const Keyframe& match, const std::vector<int>& i_query,
                    const std::vector<int>& i_match, Result& result) const {
    using RansacProblem = opengv::sac_problems::relative_pose::CentralRelativePoseSacProblem;
    using Adapter = opengv::relative_pose::CentralRelativeAdapter;
    using ProblemPnP = opengv::sac_problems::absolute_pose::AbsolutePoseSacProblem;
    using AdapterPnp = opengv::absolute_pose::CentralAbsoluteAdapter;
    const auto eigen = [](const cv::Vec3d& v) { return Eigen::Vector3d(v[0], v[1], v[2]); };

    opengv::bearingVectors_t query_versors, match_versors;
    for (size_t k = 0; k < i_query.size(); ++k) {
      query_versors.push_back(eigen(query.versors[static_cast<size_t>(i_query[k])]));
      match_versors.push_back(eigen(match.versors[static_cast<size_t>(i_match[k])]));
    }
    Adapter adapter(query_versors, match_versors);
    auto mono_problem = std::make_shared<RansacProblem>(adapter, RansacProblem::Algorithm::NISTER, random_seed_);
    // OpenGV's NISTER sample is 5 + 3 correspondences; with fewer, computeModel() fails (and prints).
    if (query_versors.size() < static_cast<size_t>(mono_problem->getSampleSize())) return;
    opengv::sac::Ransac<RansacProblem> ransac;
    ransac.sac_model_ = mono_problem;
    ransac.max_iterations_ = params_.mono_max_iterations;
    ransac.threshold_ = params_.mono_threshold;
    if (!ransac.computeModel()) return;
    if (static_cast<double>(ransac.inliers_.size()) / query_versors.size() < params_.mono_min_inlier_fraction) {
      return;
    }
    result.mono_success = true;
    result.mono_inliers = ransac.inliers_.size();
    const Eigen::Matrix3d R_query_match = ransac.model_coefficients_.block<3, 3>(0, 0);
    std::vector<int> mono_query, mono_match;
    for (const int idx : ransac.inliers_) {
      mono_query.push_back(i_query[static_cast<size_t>(idx)]);
      mono_match.push_back(i_match[static_cast<size_t>(idx)]);
    }

    opengv::bearingVectors_t bearing_vectors_query, bearing_vectors_match;
    opengv::points_t points_query, points_match;
    for (size_t k = 0; k < mono_query.size(); ++k) {
      const auto& lq = query.landmarks[static_cast<size_t>(mono_query[k])];
      const auto& lm = match.landmarks[static_cast<size_t>(mono_match[k])];
      if (cv::norm(lq) > 1e-3) {
        points_query.push_back(eigen(lq));
        bearing_vectors_match.push_back(eigen(match.versors[static_cast<size_t>(mono_match[k])]));
      }
      if (cv::norm(lm) > 1e-3) {
        points_match.push_back(eigen(lm));
        bearing_vectors_query.push_back(eigen(query.versors[static_cast<size_t>(mono_query[k])]));
      }
    }
    const double threshold =
        1.0 - std::cos(std::atan(std::sqrt(2.0) * params_.pnp_reprojection_pixels / params_.avg_focal_length));

    const auto to_pose = [](const opengv::transformation_t& T) {
      cv::Matx44d out = cv::Matx44d::eye();
      for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 4; ++c) out(r, c) = T(r, c);
      }
      return out;
    };
    cv::Matx44d mcam_T_qcam;
    {
      AdapterPnp adapter_forward(bearing_vectors_query, points_match);
      adapter_forward.setR(R_query_match.transpose());
      auto problem = std::make_shared<ProblemPnP>(adapter_forward, ProblemPnP::EPNP, random_seed_);
      opengv::sac::Ransac<ProblemPnP> forward;
      forward.sac_model_ = problem;
      forward.max_iterations_ = params_.pnp_max_iterations;
      forward.threshold_ = threshold;
      forward.probability_ = 0.99;
      if (points_match.size() >= problem->getSampleSize() && forward.computeModel()) {
        result.pnp_direction = "forward";
        result.pnp_points = points_match.size();
        result.pnp_inliers = forward.inliers_.size();
        if (forward.inliers_.size() < static_cast<size_t>(params_.pnp_min_inliers)) return;
        if (static_cast<double>(forward.inliers_.size()) / bearing_vectors_match.size() <
            params_.pnp_min_inlier_fraction) {
          return;
        }
        opengv::transformation_t T;
        problem->optimizeModelCoefficients(forward.inliers_, forward.model_coefficients_, T);
        mcam_T_qcam = to_pose(T);
      } else {
        AdapterPnp adapter_backward(bearing_vectors_match, points_query);
        adapter_backward.setR(R_query_match);
        auto backward_problem = std::make_shared<ProblemPnP>(adapter_backward, ProblemPnP::EPNP, random_seed_);
        opengv::sac::Ransac<ProblemPnP> backward;
        backward.sac_model_ = backward_problem;
        backward.max_iterations_ = params_.pnp_max_iterations;
        backward.threshold_ = threshold;
        backward.probability_ = 0.99;
        if (points_query.size() < backward_problem->getSampleSize() || !backward.computeModel()) return;
        result.pnp_direction = "backward";
        result.pnp_points = points_query.size();
        result.pnp_inliers = backward.inliers_.size();
        if (backward.inliers_.size() < static_cast<size_t>(params_.pnp_min_inliers)) return;
        if (static_cast<double>(backward.inliers_.size()) / bearing_vectors_query.size() <
            params_.pnp_min_inlier_fraction) {
          return;
        }
        opengv::transformation_t T;
        backward_problem->optimizeModelCoefficients(backward.inliers_, backward.model_coefficients_, T);
        mcam_T_qcam = inverse(to_pose(T));
      }
    }
    result.verified = true;
    result.qbody_T_mbody = query.T_base_cam * inverse(mcam_T_qcam) * inverse(match.T_base_cam);
  }

  bool random_seed_ = false;  // OpenGV seeds from the clock when true; false keeps runs repeatable
#endif

  xfeat::LighterGlueTRT& matcher_;
  Params params_;
  std::array<float, 2> image_size_;
};

std::vector<std::string> splitCsv(const std::string& line) {
  std::vector<std::string> out;
  std::string cell;
  std::stringstream ss(line);
  while (std::getline(ss, cell, ',')) out.push_back(cell);
  if (!line.empty() && line.back() == ',') out.emplace_back();
  return out;
}

const Keyframe* nearest(const Robot& robot, int64_t stamp_ns, double max_offset_s, double* offset_s) {
  const auto it = std::lower_bound(robot.frames.begin(), robot.frames.end(), stamp_ns,
                                   [](const Keyframe& f, int64_t s) { return f.stamp_ns < s; });
  const Keyframe* best = nullptr;
  int64_t best_dt = 0;
  for (auto candidate : {it, it == robot.frames.begin() ? robot.frames.end() : std::prev(it)}) {
    if (candidate == robot.frames.end()) continue;
    const int64_t dt = std::llabs(candidate->stamp_ns - stamp_ns);
    if (best == nullptr || dt < best_dt) {
      best = &*candidate;
      best_dt = dt;
    }
  }
  if (best == nullptr) return nullptr;
  *offset_s = static_cast<double>(best_dt) * 1e-9;
  return *offset_s <= max_offset_s ? best : nullptr;
}

}  // namespace

int main(int argc, char** argv) {
  std::string frames_dir, pairs_csv, output_csv, engine;
  double max_stamp_offset = 0.5;
  int threads = static_cast<int>(std::max(1u, std::thread::hardware_concurrency() * 3 / 4));
  Params params;
  po::options_description options("lcd_pnp_verification_example");
  options.add_options()("help,h", "show help")(
      "frames-dir", po::value<std::string>(&frames_dir)->required(),
      "directory of *.lcdf files (python/export_lcd_dataset_frames.py)")(
      "pairs", po::value<std::string>(&pairs_csv)->required(), "pairs CSV (see the file header)")(
      "output", po::value<std::string>(&output_csv)->required(), "per-pair results CSV")(
      "lighterglue-engine", po::value<std::string>(&engine)->required(), "LighterGlue TensorRT engine")(
      "threads", po::value<int>(&threads)->default_value(threads), "RANSAC worker threads (with OpenGV, only safe if its EPnP buffers are thread_local; see the header)")(
      "max-stamp-offset", po::value<double>(&max_stamp_offset)->default_value(max_stamp_offset),
      "largest |stamp - keyframe stamp| in seconds when pairs are given by stamp")(
      "mono-threshold", po::value<double>(&params.mono_threshold)->default_value(params.mono_threshold),
      "ransac_threshold_mono (OpenGV 1 - cos units)")(
      "mono-min-inlier-fraction",
      po::value<double>(&params.mono_min_inlier_fraction)->default_value(params.mono_min_inlier_fraction),
      "ransac_inlier_percentage_mono")(
      "pnp-reprojection-pixels",
      po::value<double>(&params.pnp_reprojection_pixels)->default_value(params.pnp_reprojection_pixels),
      "ransac_threshold")("avg-focal-length",
                          po::value<double>(&params.avg_focal_length)->default_value(params.avg_focal_length),
                          "avg_focal_length")(
      "pnp-min-inliers", po::value<int>(&params.pnp_min_inliers)->default_value(params.pnp_min_inliers),
      "geometric_verification_min_inlier_count")(
      "pnp-max-iterations", po::value<int>(&params.pnp_max_iterations)->default_value(params.pnp_max_iterations),
      "max_ransac_iterations")("ransac", po::value<std::string>()->default_value(
#ifdef HAVE_OPENGV
                                                 "opengv"
#else
                                                 "opencv"
#endif
                                                 ),
                               "opengv (as the SLAM, needs an OpenGV build) or opencv");
  po::variables_map vm;
  try {
    po::store(po::parse_command_line(argc, argv, options), vm);
    if (vm.count("help")) {
      std::cout << options << '\n';
      return 0;
    }
    po::notify(vm);
    const std::string ransac = vm["ransac"].as<std::string>();
    if (ransac != "opengv" && ransac != "opencv") throw std::invalid_argument("--ransac must be opengv or opencv");
#ifndef HAVE_OPENGV
    if (ransac == "opengv") throw std::invalid_argument("built without OpenGV; use --ransac opencv");
#endif
    params.use_opengv = ransac == "opengv";
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n' << options << '\n';
    return 1;
  }

  std::map<std::string, Robot> robots;
  for (const auto& entry : fs::directory_iterator(frames_dir)) {
    if (entry.path().extension() != ".lcdf") continue;
    Robot robot = loadRobot(entry.path());
    std::cout << "Loaded " << robot.name << ": " << robot.frames.size() << " keyframes\n";
    robots.emplace(robot.name, std::move(robot));
  }
  if (robots.empty()) throw std::runtime_error("No .lcdf files in " + frames_dir);
  const Robot& any = robots.begin()->second;
  const std::array<float, 2> image_size = {static_cast<float>(any.width ? any.width : 640),
                                           static_cast<float>(any.height ? any.height : 480)};

  xfeat::LighterGlueTRT matcher(engine);
  Verifier verifier(matcher, params, image_size);

  std::ifstream pairs(pairs_csv);
  if (!pairs) throw std::runtime_error("Cannot open " + pairs_csv);
  std::string line;
  std::getline(pairs, line);
  const auto header = splitCsv(line);
  std::map<std::string, size_t> column;
  for (size_t i = 0; i < header.size(); ++i) column[header[i]] = i;
  const bool by_frame = column.count("query_frame") && column.count("match_frame");
  const bool by_stamp = column.count("query_stamp_ns") && column.count("match_stamp_ns");
  if (!column.count("query_robot") || !column.count("match_robot") || (!by_frame && !by_stamp)) {
    throw std::runtime_error("Pairs CSV needs query_robot, match_robot and frame ids or stamps");
  }

  std::ofstream out(output_csv);
  out << "pair_id,query_robot,query_frame,query_stamp_ns,query_offset_s,match_robot,match_frame,match_stamp_ns,"
         "match_offset_s,query_keypoints,match_keypoints,lg_matches,f_inliers,f_accepted,mono_inliers,mono_success,"
         "pnp_direction,pnp_points,pnp_inliers,verified,"
         "T00,T01,T02,T03,T10,T11,T12,T13,T20,T21,T22,T23\n";
  out << std::setprecision(10);
  // Resolve every row to a keyframe pair, then match the unique pairs on the GPU and run the
  // RANSAC stages on a thread pool.
  struct Row {
    std::string pair_id, query_robot, match_robot;
    double q_offset = 0.0, m_offset = 0.0;
    long unique = -1;  // index into unique_pairs, -1 without a keyframe
  };
  std::vector<Row> rows;
  std::vector<std::pair<const Keyframe*, const Keyframe*>> unique_pairs;
  std::map<std::pair<const Keyframe*, const Keyframe*>, long> unique_index;
  while (std::getline(pairs, line)) {
    if (line.empty()) continue;
    const auto cells = splitCsv(line);
    Row row;
    row.pair_id = column.count("pair_id") ? cells.at(column["pair_id"]) : std::to_string(rows.size());
    row.query_robot = cells.at(column["query_robot"]);
    row.match_robot = cells.at(column["match_robot"]);
    const auto qr = robots.find(row.query_robot);
    const auto mr = robots.find(row.match_robot);
    const Keyframe* q = nullptr;
    const Keyframe* m = nullptr;
    if (qr != robots.end() && mr != robots.end()) {
      if (by_frame) {
        const auto qi = qr->second.by_frame_id.find(std::stoll(cells.at(column["query_frame"])));
        const auto mi = mr->second.by_frame_id.find(std::stoll(cells.at(column["match_frame"])));
        if (qi != qr->second.by_frame_id.end()) q = &qr->second.frames[qi->second];
        if (mi != mr->second.by_frame_id.end()) m = &mr->second.frames[mi->second];
      } else {
        q = nearest(qr->second, std::stoll(cells.at(column["query_stamp_ns"])), max_stamp_offset, &row.q_offset);
        m = nearest(mr->second, std::stoll(cells.at(column["match_stamp_ns"])), max_stamp_offset, &row.m_offset);
      }
    }
    if (q != nullptr && m != nullptr) {
      const auto key = std::make_pair(q, m);
      const auto [it, inserted] = unique_index.emplace(key, static_cast<long>(unique_pairs.size()));
      if (inserted) unique_pairs.push_back(key);
      row.unique = it->second;
    }
    rows.push_back(std::move(row));
  }

  const auto start = std::chrono::steady_clock::now();
  std::vector<Verifier::Matches> matches(unique_pairs.size());
  double lg_ms = 0.0;
  for (size_t i = 0; i < unique_pairs.size(); ++i) {
    matches[i] = verifier.match(*unique_pairs[i].first, *unique_pairs[i].second);
    lg_ms += matches[i].lg_ms;
    if ((i + 1) % 20000 == 0) std::cout << "  matched " << i + 1 << " / " << unique_pairs.size() << std::endl;
  }
  std::vector<Result> results(unique_pairs.size());
  std::atomic<size_t> next{0};
  std::vector<std::thread> workers;
  for (int t = 0; t < std::max(1, threads); ++t) {
    workers.emplace_back([&] {
      for (size_t i = next++; i < unique_pairs.size(); i = next++) {
        results[i] = verifier.geometry(*unique_pairs[i].first, *unique_pairs[i].second, matches[i]);
      }
    });
  }
  for (auto& worker : workers) worker.join();

  size_t missing = 0, verified = 0, f_accepted = 0;
  for (const Row& row : rows) {
    if (row.unique < 0) {
      ++missing;
      out << row.pair_id << ',' << row.query_robot << ",,,," << row.match_robot
          << ",,,,,,,,,,,missing,,,,,,,,,,,,,,,\n";
      continue;
    }
    const Keyframe* q = unique_pairs[static_cast<size_t>(row.unique)].first;
    const Keyframe* m = unique_pairs[static_cast<size_t>(row.unique)].second;
    const Result& r = results[static_cast<size_t>(row.unique)];
    verified += r.verified;
    f_accepted += r.f_accepted;
    out << row.pair_id << ',' << row.query_robot << ',' << q->frame_id << ',' << q->stamp_ns << ',' << row.q_offset
        << ',' << row.match_robot << ',' << m->frame_id << ',' << m->stamp_ns << ',' << row.m_offset << ','
        << q->keypoints.rows << ',' << m->keypoints.rows << ',' << r.lg_matches << ',' << r.f_inliers << ','
        << r.f_accepted << ',' << r.mono_inliers << ',' << r.mono_success << ',' << r.pnp_direction << ','
        << r.pnp_points << ',' << r.pnp_inliers << ',' << r.verified;
    for (int rr = 0; rr < 3; ++rr) {
      for (int cc = 0; cc < 4; ++cc) out << ',' << r.qbody_T_mbody(rr, cc);
    }
    out << '\n';
  }
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  std::cout << rows.size() << " pairs (" << unique_pairs.size() << " unique keyframe pairs, " << missing
            << " without a keyframe), " << verified << " verified (PnP), " << f_accepted
            << " accepted by the 2D check; " << seconds << " s, LighterGlue " << lg_ms << " ms\n";
  return 0;
}

#else
#include <iostream>
int main() {
  std::cerr << "lcd_pnp_verification_example needs TensorRT\n";
  return 1;
}
#endif
