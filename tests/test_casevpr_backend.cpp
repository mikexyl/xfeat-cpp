#include <gtest/gtest.h>

#include <cmath>
#include <opencv2/core.hpp>
#include <vector>

#include "xfeat-cpp/place_recognition/casevpr_backend.h"
#include "xfeat-cpp/place_recognition/detail/antialias_resize.h"

namespace {

constexpr int kDim = 64;

cv::Mat normalized(const cv::Mat& row) {
  cv::Mat out = row.clone();
  out /= cv::norm(out, cv::NORM_L2);
  return out;
}

std::vector<cv::Mat> randomFrames(int count, uint64_t seed) {
  cv::RNG rng(seed);
  std::vector<cv::Mat> frames;
  for (int i = 0; i < count; ++i) {
    cv::Mat row(1, kDim, CV_32F);
    rng.fill(row, cv::RNG::NORMAL, 0.0, 1.0);
    frames.push_back(normalized(row));
  }
  return frames;
}

cv::Mat noisy(const cv::Mat& row, double sigma, cv::RNG& rng) {
  cv::Mat noise(1, kDim, CV_32F);
  rng.fill(noise, cv::RNG::NORMAL, 0.0, sigma);
  return normalized(row + noise);
}

// Sequence descriptors like CaseVPR's front-end: empty until the window is full,
// then the normalized mean of the last seq_length frame descriptors.
std::vector<cv::Mat> sequenceDescriptors(const std::vector<cv::Mat>& frames, int seq_length) {
  std::vector<cv::Mat> sequences(frames.size());
  for (size_t k = seq_length - 1; k < frames.size(); ++k) {
    cv::Mat sum = cv::Mat::zeros(1, kDim, CV_32F);
    for (int j = 0; j < seq_length; ++j) sum += frames[k - j];
    sequences[k] = normalized(sum);
  }
  return sequences;
}

}  // namespace

TEST(AntialiasResize, MatchesPyTorchAntialiasedBilinear) {
  // torch.nn.functional.interpolate(mode="bilinear", antialias=True, align_corners=False).
  cv::Mat source(7, 10, CV_32F);
  for (int y = 0; y < source.rows; ++y) {
    for (int x = 0; x < source.cols; ++x) source.at<float>(y, x) = static_cast<float>(((7 * y + 3 * x) % 17) * 13);
  }
  const float downscaled[3][4] = {{84.711037f, 119.117142f, 101.845711f, 93.659081f},
                                  {93.363647f, 112.320007f, 109.200005f, 103.409088f},
                                  {95.853905f, 94.268578f, 112.988571f, 104.801941f}};
  const cv::Mat down = xfeat::detail::resize_bilinear_antialias(source, cv::Size(4, 3));
  ASSERT_EQ(down.type(), CV_32F);
  for (int y = 0; y < 3; ++y) {
    for (int x = 0; x < 4; ++x) EXPECT_NEAR(down.at<float>(y, x), downscaled[y][x], 1e-3) << y << "," << x;
  }

  const float upscaled_rows[2][13] = {{0.0f,
                                       25.5f,
                                       55.500004f,
                                       85.5f,
                                       115.5f,
                                       145.5f,
                                       175.500015f,
                                       145.999985f,
                                       14.500006f,
                                       44.500004f,
                                       74.500008f,
                                       104.500008f,
                                       130.0f},
                                      {41.363636f,
                                       66.863632f,
                                       96.863640f,
                                       126.863632f,
                                       156.863632f,
                                       113.454544f,
                                       116.409103f,
                                       113.954544f,
                                       55.863640f,
                                       85.863640f,
                                       115.863640f,
                                       111.090904f,
                                       70.909096f}};
  const cv::Mat up = xfeat::detail::resize_bilinear_antialias(source, cv::Size(13, 11));
  for (int y = 0; y < 2; ++y) {
    for (int x = 0; x < 13; ++x) EXPECT_NEAR(up.at<float>(y, x), upscaled_rows[y][x], 1e-3) << y << "," << x;
  }

  // Three-channel 8-bit input resizes each channel like the float single-channel image.
  cv::Mat bytes;
  source.convertTo(bytes, CV_8U);
  cv::Mat color;
  cv::merge(std::vector<cv::Mat>{bytes, bytes, bytes}, color);
  const cv::Mat color_down = xfeat::detail::resize_bilinear_antialias(color, cv::Size(4, 3));
  ASSERT_EQ(color_down.type(), CV_32FC3);
  for (int y = 0; y < 3; ++y) {
    for (int x = 0; x < 4; ++x) {
      for (int c = 0; c < 3; ++c) EXPECT_NEAR(color_down.at<cv::Vec3f>(y, x)[c], downscaled[y][x], 1e-3);
    }
  }
}

TEST(CaseVprBackend, ReferenceModeRecoversTheAlignedTraversal) {
  // Reference traversal of 200 frames; the query traversal revisits frames 60..159.
  const auto reference = randomFrames(200, 1);
  cv::RNG rng(2);
  std::vector<cv::Mat> query;
  for (int k = 0; k < 100; ++k) query.push_back(noisy(reference[60 + k], 0.01, rng));

  xfeat::CaseVprBackend backend;
  const int seq_length = backend.params().seq_length;
  backend.set_reference(reference, sequenceDescriptors(reference, seq_length));
  const auto query_sequences = sequenceDescriptors(query, seq_length);
  int matches = 0;
  for (int k = 0; k < static_cast<int>(query.size()); ++k) {
    const auto match = backend.add_frame(query[k], query_sequences[k], 0.0);
    // CaseVPR starts searching the reference with the ds-th query frame.
    if (k < backend.params().ds - 1) {
      EXPECT_FALSE(match.has_value()) << k;
      continue;
    }
    ASSERT_TRUE(match.has_value()) << k;
    ++matches;
    EXPECT_EQ(match->query_index, k);
    EXPECT_EQ(match->reference_index, 60 + k);
    ASSERT_EQ(match->path.size(), static_cast<size_t>(backend.params().ds));
    for (int c = 0; c < backend.params().ds; ++c) EXPECT_EQ(match->path[c], 60 + k - backend.params().ds + 1 + c);
    EXPECT_GE(match->tf_value, 0.0f);
    EXPECT_LT(match->tf_value, 0.1f);
    EXPECT_GT(backend.score(*match), 0.98);
  }
  EXPECT_EQ(matches, 100 - backend.params().ds + 1);
}

TEST(CaseVprBackend, OnlineModeOnlyMatchesOldEnoughFrames) {
  // 200 distinct frames at 1 Hz, then frames 20..99 are revisited.
  auto frames = randomFrames(200, 3);
  cv::RNG rng(4);
  for (int k = 20; k < 100; ++k) frames.push_back(noisy(frames[k], 0.01, rng));

  xfeat::CaseVprBackend::Params params;
  params.min_time_separation = 30.0;
  xfeat::CaseVprBackend backend(params);
  const auto sequences = sequenceDescriptors(frames, params.seq_length);
  int revisit_matches = 0;
  for (int k = 0; k < static_cast<int>(frames.size()); ++k) {
    const auto match = backend.add_frame(frames[k], sequences[k], static_cast<double>(k));
    if (!match) continue;
    EXPECT_EQ(match->query_index, k);
    EXPECT_GE(k - match->reference_index, 30) << "match inside the exclusion window";
    if (k >= 200 + params.seq_length - 1) {
      EXPECT_EQ(match->reference_index, k - 180) << k;
      ++revisit_matches;
    }
  }
  EXPECT_EQ(revisit_matches, 80 - params.seq_length + 1);
}

TEST(CaseVprBackend, RejectsInconsistentInput) {
  const auto frames = randomFrames(30, 5);
  const auto sequences = sequenceDescriptors(frames, 5);

  xfeat::CaseVprBackend backend;
  // A sequence descriptor needs seq_length frames of its traversal.
  EXPECT_THROW(backend.add_frame(frames[0], sequences[10], 0.0), std::invalid_argument);
  backend.reset();
  backend.add_frame(frames[0], cv::Mat(), 1.0);
  const cv::Mat wider = normalized(cv::Mat::ones(1, kDim + 1, CV_32F));
  EXPECT_THROW(backend.add_frame(wider, cv::Mat(), 2.0), std::invalid_argument);      // descriptor size changed
  EXPECT_THROW(backend.add_frame(frames[1], cv::Mat(), 0.5), std::invalid_argument);  // time went backwards
  EXPECT_THROW(backend.add_frame(cv::Mat::zeros(1, kDim, CV_32F), cv::Mat(), 2.0), std::invalid_argument);

  // Once searching starts, every frame needs its sequence descriptor.
  backend.reset();
  EXPECT_THROW(
      {
        for (int k = 0; k < 30; ++k) backend.add_frame(frames[k], k < 25 ? sequences[k] : cv::Mat(), k * 10.0);
      },
      std::invalid_argument);

  EXPECT_THROW(backend.set_reference(std::vector<cv::Mat>(frames.begin(), frames.begin() + 5), std::vector<cv::Mat>(5)),
               std::invalid_argument);
  xfeat::CaseVprBackend::Params bad;
  bad.seq_length = bad.ds + 1;
  EXPECT_THROW(static_cast<void>(xfeat::CaseVprBackend{bad}), std::invalid_argument);
}
