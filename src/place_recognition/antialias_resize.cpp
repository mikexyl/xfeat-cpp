#include "xfeat-cpp/place_recognition/detail/antialias_resize.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace xfeat {
namespace detail {
namespace {

// Filter taps of one output axis, laid out as in PyTorch's upsample_aa kernels.
struct AxisTaps {
  std::vector<int> first;      // first source index per output index
  std::vector<int> count;      // number of taps per output index
  std::vector<float> weights;  // normalized weights, max_taps per output index
  int max_taps = 0;
};

AxisTaps compute_taps(int input_size, int output_size) {
  // area_pixel_compute_scale(align_corners=false) and the bilinear filter
  // (interp_size 2) of PyTorch's antialiased interpolation.
  const float scale = static_cast<float>(input_size) / static_cast<float>(output_size);
  const float support = scale >= 1.0f ? scale : 1.0f;
  const float inverse_scale = scale >= 1.0f ? 1.0f / scale : 1.0f;

  AxisTaps taps;
  taps.max_taps = static_cast<int>(std::ceil(support)) * 2 + 1;
  taps.first.resize(output_size);
  taps.count.resize(output_size);
  taps.weights.assign(static_cast<size_t>(output_size) * taps.max_taps, 0.0f);
  for (int i = 0; i < output_size; ++i) {
    const float center = scale * (static_cast<float>(i) + 0.5f);
    // static_cast truncates toward zero, as in PyTorch.
    const int first = std::max(static_cast<int>(center - support + 0.5f), 0);
    const int count =
        std::clamp(std::min(static_cast<int>(center + support + 0.5f), input_size) - first, 0, taps.max_taps);
    float* weights = taps.weights.data() + static_cast<size_t>(i) * taps.max_taps;
    float total = 0.0f;
    for (int j = 0; j < count; ++j) {
      const float x = (static_cast<float>(j + first) - center + 0.5f) * inverse_scale;
      const float weight = std::max(0.0f, 1.0f - std::fabs(x));
      weights[j] = weight;
      total += weight;
    }
    if (total != 0.0f) {
      for (int j = 0; j < count; ++j) weights[j] /= total;
    }
    taps.first[i] = first;
    taps.count[i] = count;
  }
  return taps;
}

template <typename T>
void horizontal_pass(const cv::Mat& src, const AxisTaps& taps, cv::Mat& dst) {
  const int channels = src.channels();
  const int width = dst.cols;
  cv::parallel_for_(cv::Range(0, src.rows), [&](const cv::Range& rows) {
    for (int y = rows.start; y < rows.end; ++y) {
      const T* in = src.ptr<T>(y);
      float* out = dst.ptr<float>(y);
      for (int x = 0; x < width; ++x) {
        const float* weights = taps.weights.data() + static_cast<size_t>(x) * taps.max_taps;
        const T* first = in + static_cast<size_t>(taps.first[x]) * channels;
        for (int c = 0; c < channels; ++c) {
          float sum = static_cast<float>(first[c]) * weights[0];
          for (int j = 1; j < taps.count[x]; ++j) {
            sum += static_cast<float>(first[static_cast<size_t>(j) * channels + c]) * weights[j];
          }
          out[static_cast<size_t>(x) * channels + c] = sum;
        }
      }
    }
  });
}

}  // namespace

cv::Mat resize_bilinear_antialias(const cv::Mat& src, cv::Size size) {
  if (src.empty()) throw std::invalid_argument("resize_bilinear_antialias: empty input");
  if (size.width <= 0 || size.height <= 0) throw std::invalid_argument("resize_bilinear_antialias: invalid size");
  if (src.depth() != CV_8U && src.depth() != CV_32F) {
    throw std::invalid_argument("resize_bilinear_antialias: input must be CV_8U or CV_32F");
  }
  const int channels = src.channels();
  if (channels != 1 && channels != 3) {
    throw std::invalid_argument("resize_bilinear_antialias: input must have one or three channels");
  }

  const AxisTaps horizontal = compute_taps(src.cols, size.width);
  const AxisTaps vertical = compute_taps(src.rows, size.height);

  // PyTorch's kernel sums each source row over the horizontal taps, then those
  // row sums over the vertical taps; the same order is used here.
  cv::Mat rows(src.rows, size.width, CV_32FC(channels));
  if (src.depth() == CV_8U) {
    horizontal_pass<uint8_t>(src, horizontal, rows);
  } else {
    horizontal_pass<float>(src, horizontal, rows);
  }

  cv::Mat dst(size, CV_32FC(channels));
  const size_t row_values = static_cast<size_t>(size.width) * channels;
  cv::parallel_for_(cv::Range(0, size.height), [&](const cv::Range& range) {
    for (int y = range.start; y < range.end; ++y) {
      const float* weights = vertical.weights.data() + static_cast<size_t>(y) * vertical.max_taps;
      const int first = vertical.first[y];
      float* out = dst.ptr<float>(y);
      for (size_t k = 0; k < row_values; ++k) {
        float sum = rows.ptr<float>(first)[k] * weights[0];
        for (int j = 1; j < vertical.count[y]; ++j) sum += rows.ptr<float>(first + j)[k] * weights[j];
        out[k] = sum;
      }
    }
  });
  return dst;
}

}  // namespace detail
}  // namespace xfeat
