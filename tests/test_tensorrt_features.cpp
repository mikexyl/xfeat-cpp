#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <string>
#include <vector>

#include "xfeat-cpp/place_recognition/mixvpr_onnx.h"

#ifdef HAVE_TENSORRT
#include "xfeat-cpp/lighterglue_trt.h"
#include "xfeat-cpp/place_recognition/casevpr_trt.h"
#include "xfeat-cpp/place_recognition/jist_trt.h"
#include "xfeat-cpp/place_recognition/mixvpr_trt.h"
#include "xfeat-cpp/xfeat_trt.h"
#endif

namespace {

std::string sourcePath(const std::string& relative) { return std::string(XFEAT_CPP_SOURCE_DIR) + "/" + relative; }

const char* requiredEnvironment(const char* name) {
  const char* value = std::getenv(name);
  if (value == nullptr || std::string(value).empty()) {
    return nullptr;
  }
  return value;
}

double cosine(const cv::Mat& lhs, const cv::Mat& rhs) {
  return lhs.dot(rhs) / (cv::norm(lhs, cv::NORM_L2) * cv::norm(rhs, cv::NORM_L2));
}

#ifdef HAVE_TENSORRT
std::unique_ptr<xfeat::CaseVprTRT> makeCaseVpr() {
  const char* backbone = requiredEnvironment("CASEVPR_TRT_BACKBONE_ENGINE");
  const char* encoder = requiredEnvironment("CASEVPR_TRT_ENCODER_ENGINE");
  if (backbone == nullptr || encoder == nullptr) return nullptr;
  xfeat::CaseVprTRT::Params params;
  params.model_path = backbone;
  params.encoder_model_path = encoder;
  return std::make_unique<xfeat::CaseVprTRT>(params);
}

std::vector<cv::Mat> caseVprTestFrames() {
  const cv::Mat first = cv::imread(sourcePath("image/sample1.jpg"), cv::IMREAD_COLOR);
  const cv::Mat second = cv::imread(sourcePath("image/sample2.jpg"), cv::IMREAD_COLOR);
  if (first.empty() || second.empty()) return {};
  cv::Mat first_flipped;
  cv::Mat second_flipped;
  cv::flip(first, first_flipped, 1);
  cv::flip(second, second_flipped, 1);
  return {first, second, first_flipped, second_flipped, first, second};
}
#endif

}  // namespace

TEST(TensorRTFeatures, XFeatSmokeRunsWhenEngineIsProvided) {
#ifndef HAVE_TENSORRT
  GTEST_SKIP() << "TensorRT support is not available";
#else
  const char* engine = requiredEnvironment("XFEAT_TRT_ENGINE");
  if (engine == nullptr) GTEST_SKIP() << "XFEAT_TRT_ENGINE is not set";
  const cv::Mat image = cv::imread(sourcePath("image/sample1.jpg"), cv::IMREAD_COLOR);
  ASSERT_FALSE(image.empty());

  xfeat::XFeatTRT model({.engine_path = engine});
  const xfeat::DetectionResult result = model.detect_and_compute(image, 500);
  EXPECT_GT(result.keypoints.rows, 0);
  EXPECT_LE(result.keypoints.rows, 500);
  EXPECT_EQ(result.keypoints.rows, result.scores.rows);
  EXPECT_EQ(result.keypoints.rows, result.descriptors.rows);
  EXPECT_EQ(result.descriptors.cols, 64);
#endif
}

TEST(TensorRTFeatures, LighterGlueSmokeRunsWhenEnginesAreProvided) {
#ifndef HAVE_TENSORRT
  GTEST_SKIP() << "TensorRT support is not available";
#else
  const char* xfeat_engine = requiredEnvironment("XFEAT_TRT_ENGINE");
  const char* lighterglue_engine = requiredEnvironment("LIGHTERGLUE_TRT_ENGINE");
  if (xfeat_engine == nullptr || lighterglue_engine == nullptr) {
    GTEST_SKIP() << "XFEAT_TRT_ENGINE and LIGHTERGLUE_TRT_ENGINE must both be set";
  }
  const cv::Mat image0 = cv::imread(sourcePath("image/sample1.jpg"), cv::IMREAD_COLOR);
  const cv::Mat image1 = cv::imread(sourcePath("image/sample2.jpg"), cv::IMREAD_COLOR);
  ASSERT_FALSE(image0.empty());
  ASSERT_FALSE(image1.empty());

  xfeat::XFeatTRT extractor({.engine_path = xfeat_engine});
  const xfeat::DetectionResult features0 = extractor.detect_and_compute(image0, 500);
  const xfeat::DetectionResult features1 = extractor.detect_and_compute(image1, 500);
  ASSERT_GT(features0.keypoints.rows, 0);
  ASSERT_GT(features1.keypoints.rows, 0);

  xfeat::LighterGlueTRT matcher(lighterglue_engine);
  const std::array<float, 2> size0 = {static_cast<float>(image0.cols), static_cast<float>(image0.rows)};
  const std::array<float, 2> size1 = {static_cast<float>(image1.cols), static_cast<float>(image1.rows)};
  std::vector<float> scores;
  const auto matches = matcher.match(features0, size0, features1, size1, -1.0f, &scores);
  EXPECT_EQ(matches.size(), static_cast<size_t>(features0.keypoints.rows));
  EXPECT_EQ(scores.size(), static_cast<size_t>(features0.keypoints.rows));
#endif
}

TEST(TensorRTFeatures, LighterGlueHandlesMinimumDynamicShape) {
#ifndef HAVE_TENSORRT
  GTEST_SKIP() << "TensorRT support is not available";
#else
  const char* engine = requiredEnvironment("LIGHTERGLUE_TRT_ENGINE");
  if (engine == nullptr) GTEST_SKIP() << "LIGHTERGLUE_TRT_ENGINE is not set";
  const std::vector<float> keypoint = {20.0f, 20.0f};
  std::vector<float> descriptor(64, 0.0f);
  descriptor.front() = 1.0f;
  const std::array<float, 2> image_size = {320.0f, 224.0f};

  xfeat::LighterGlueTRT matcher(engine);
  const auto [matches, scores] = matcher.match(keypoint, descriptor, image_size, keypoint, descriptor, image_size);
  EXPECT_EQ(matches.size(), scores.size());
#endif
}

TEST(TensorRTFeatures, JistSmokeRunsWhenEngineIsProvided) {
#ifndef HAVE_TENSORRT
  GTEST_SKIP() << "TensorRT support is not available";
#else
  const char* engine = requiredEnvironment("JIST_TRT_ENGINE");
  if (engine == nullptr) GTEST_SKIP() << "JIST_TRT_ENGINE is not set";
  const cv::Mat image = cv::imread(sourcePath("image/sample1.jpg"), cv::IMREAD_COLOR);
  ASSERT_FALSE(image.empty());

  xfeat::JistTRT::Params params;
  params.model_path = engine;
  xfeat::JistTRT model(params);
  const cv::Mat descriptor = model.infer(std::vector<cv::Mat>(model.get_seq_length(), image));
  EXPECT_EQ(descriptor.rows, 1);
  EXPECT_EQ(descriptor.cols, model.get_descriptor_dim());
  EXPECT_EQ(descriptor.type(), CV_32F);
  EXPECT_NEAR(cv::norm(descriptor, cv::NORM_L2), 1.0, 1e-4);
#endif
}

TEST(TensorRTFeatures, MixVPRSmokeRunsWhenEngineIsProvided) {
#ifndef HAVE_TENSORRT
  GTEST_SKIP() << "TensorRT support is not available";
#else
  const char* engine = requiredEnvironment("MIXVPR_TRT_ENGINE");
  if (engine == nullptr) GTEST_SKIP() << "MIXVPR_TRT_ENGINE is not set";
  const cv::Mat image = cv::imread(sourcePath("image/sample1.jpg"), cv::IMREAD_COLOR);
  ASSERT_FALSE(image.empty());

  xfeat::MixVPRTRT::Params params;
  params.model_path = engine;
  xfeat::MixVPRTRT model(params);
  const cv::Mat descriptor = model.infer(image);
  EXPECT_EQ(descriptor.rows, 1);
  EXPECT_EQ(descriptor.cols, 4096);
  EXPECT_EQ(descriptor.cols, model.get_descriptor_dim());
  EXPECT_EQ(descriptor.type(), CV_32F);
  EXPECT_NEAR(cv::norm(descriptor, cv::NORM_L2), 1.0, 1e-4);
#endif
}

TEST(TensorRTFeatures, MixVPRTensorRTAgreesWithONNXRuntime) {
#ifndef HAVE_TENSORRT
  GTEST_SKIP() << "TensorRT support is not available";
#else
  const char* engine = requiredEnvironment("MIXVPR_TRT_ENGINE");
  const char* onnx = requiredEnvironment("MIXVPR_ONNX_MODEL");
  if (engine == nullptr || onnx == nullptr) {
    GTEST_SKIP() << "MIXVPR_TRT_ENGINE and MIXVPR_ONNX_MODEL must both be set";
  }
  const cv::Mat image = cv::imread(sourcePath("image/sample1.jpg"), cv::IMREAD_COLOR);
  ASSERT_FALSE(image.empty());

  Ort::Env environment(ORT_LOGGING_LEVEL_WARNING, "mixvpr-backend-test");
  xfeat::MixVPRONNX::Params onnx_params;
  onnx_params.model_path = onnx;
  onnx_params.use_gpu = false;
  xfeat::MixVPRONNX onnx_model(environment, onnx_params);

  xfeat::MixVPRTRT::Params trt_params;
  trt_params.model_path = engine;
  xfeat::MixVPRTRT trt_model(trt_params);
  const cv::Mat expected = onnx_model.infer(image);
  const cv::Mat actual = trt_model.infer(image);
  ASSERT_EQ(actual.size(), expected.size());
  EXPECT_GT(actual.dot(expected), 0.999f);
#endif
}

TEST(TensorRTFeatures, CaseVprWindowsTokensAndStreamingAgree) {
#ifndef HAVE_TENSORRT
  GTEST_SKIP() << "TensorRT support is not available";
#else
  const auto model = makeCaseVpr();
  if (!model) GTEST_SKIP() << "CASEVPR_TRT_BACKBONE_ENGINE and CASEVPR_TRT_ENCODER_ENGINE must both be set";
  const std::vector<cv::Mat> frames = caseVprTestFrames();
  ASSERT_EQ(frames.size(), 6u);
  const int seq_length = model->get_seq_length();
  ASSERT_EQ(seq_length, 5);
  ASSERT_EQ(model->get_descriptor_dim(), model->get_tokens_per_frame() * model->get_token_dim());
  const std::vector<cv::Mat> window(frames.begin(), frames.begin() + seq_length);

  // An FP16 backbone picks different kernels per batch size, so results that go
  // through different batch sizes agree to about 0.99985 cosine, not exactly.
  constexpr double kSameInput = 0.999;

  // The backbone is per image: a batch gives the tokens of single images.
  const std::vector<cv::Mat> batched = model->extract_tokens(window);
  ASSERT_EQ(batched.size(), window.size());
  for (size_t i = 0; i < window.size(); ++i) {
    const cv::Mat single = model->extract_tokens(window[i]);
    ASSERT_EQ(single.rows, model->get_tokens_per_frame());
    ASSERT_EQ(single.cols, model->get_token_dim());
    EXPECT_GT(cosine(single.reshape(1, 1), batched[i].reshape(1, 1)), kSameInput) << i;
  }

  const auto result = model->infer_with_frame_descriptors(window);
  ASSERT_EQ(result.frame_descriptors.rows, seq_length);
  ASSERT_EQ(result.frame_descriptors.cols, model->get_descriptor_dim());
  ASSERT_EQ(result.sequence_descriptor.rows, 1);
  for (int i = 0; i < seq_length; ++i) {
    EXPECT_NEAR(cv::norm(result.frame_descriptors.row(i), cv::NORM_L2), 1.0, 1e-4);
  }
  EXPECT_NEAR(cv::norm(result.sequence_descriptor, cv::NORM_L2), 1.0, 1e-4);
  EXPECT_GT(cosine(model->infer(window), result.sequence_descriptor), 0.99999);

  // The cross-frame encoder makes a frame's descriptor depend on its window.
  const cv::Mat single_first = model->infer(frames[0]);
  EXPECT_NEAR(cv::norm(single_first, cv::NORM_L2), 1.0, 1e-4);
  EXPECT_LT(cosine(single_first, result.frame_descriptors.row(0)), 0.99);

  // Streaming front-end: single-image descriptors until the window is full, then
  // the newest frame of the last seq_length frames.
  model->reset_stream();
  for (size_t i = 0; i < frames.size(); ++i) {
    const auto streamed = model->process_frame(frames[i]);
    if (i + 1 < static_cast<size_t>(seq_length)) {
      EXPECT_TRUE(streamed.sequence_descriptor.empty()) << i;
      EXPECT_GT(cosine(streamed.frame_descriptor, model->infer(frames[i])), kSameInput) << i;
      continue;
    }
    const std::vector<cv::Mat> last(frames.begin() + (i + 1 - seq_length), frames.begin() + i + 1);
    const auto expected = model->infer_with_frame_descriptors(last);
    ASSERT_FALSE(streamed.sequence_descriptor.empty()) << i;
    EXPECT_GT(cosine(streamed.frame_descriptor, expected.frame_descriptors.row(seq_length - 1)), kSameInput) << i;
    EXPECT_GT(cosine(streamed.sequence_descriptor, expected.sequence_descriptor), kSameInput) << i;
  }
  EXPECT_THROW(model->infer(std::vector<cv::Mat>(frames.begin(), frames.begin() + 2)), std::invalid_argument);
#endif
}

TEST(TensorRTFeatures, CaseVprMatchesPyTorchReference) {
#ifndef HAVE_TENSORRT
  GTEST_SKIP() << "TensorRT support is not available";
#else
  // CASEVPR_TRT_REFERENCE_DIR: written by python/export_casevpr_to_onnx.py --reference-dir.
  const char* directory = requiredEnvironment("CASEVPR_TRT_REFERENCE_DIR");
  const auto model = makeCaseVpr();
  if (!model || directory == nullptr) {
    GTEST_SKIP() << "CASEVPR_TRT_BACKBONE_ENGINE, CASEVPR_TRT_ENCODER_ENGINE and CASEVPR_TRT_REFERENCE_DIR must be set";
  }
  std::ifstream list(std::string(directory) + "/images.txt");
  ASSERT_TRUE(list.good());
  std::vector<cv::Mat> images;
  for (std::string path; std::getline(list, path);) {
    if (path.empty()) continue;
    images.push_back(cv::imread(path, cv::IMREAD_COLOR));
    ASSERT_FALSE(images.back().empty()) << path;
  }
  ASSERT_EQ(images.size(), static_cast<size_t>(model->get_seq_length()));

  // reference.bin: frame descriptors, the sequence descriptor, single-image descriptors.
  const int dim = model->get_descriptor_dim();
  const int frames = static_cast<int>(images.size());
  cv::Mat reference(2 * frames + 1, dim, CV_32F);
  std::ifstream values(std::string(directory) + "/reference.bin", std::ios::binary);
  values.read(reinterpret_cast<char*>(reference.ptr<float>()), reference.total() * sizeof(float));
  ASSERT_TRUE(values.good());

  // FP16 backbone engines agree to about 0.9996 median cosine; FP32 ones to 0.99999.
  const auto result = model->infer_with_frame_descriptors(images);
  for (int i = 0; i < frames; ++i) {
    EXPECT_GT(cosine(result.frame_descriptors.row(i), reference.row(i)), 0.995) << "frame " << i;
    EXPECT_GT(cosine(model->infer(images[i]), reference.row(frames + 1 + i)), 0.995) << "single " << i;
  }
  EXPECT_GT(cosine(result.sequence_descriptor, reference.row(frames)), 0.998);
#endif
}
