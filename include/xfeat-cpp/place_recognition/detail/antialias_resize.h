#pragma once

#include <opencv2/core.hpp>

namespace xfeat {
namespace detail {

/**
 * @brief Bilinear resize with PyTorch's antialiasing.
 *
 * Reproduces torch.nn.functional.interpolate(mode="bilinear", antialias=True,
 * align_corners=False): when downscaling, the triangle filter is widened by the
 * scale factor, so every source pixel contributes (cv::INTER_LINEAR samples only
 * 2x2 pixels, cv::INTER_AREA uses a box filter). Weights and sums are computed in
 * float in the same order as PyTorch's kernel, so results agree to float rounding.
 *
 * @param src  CV_8U or CV_32F image with one or three channels
 * @param size output size (width, height)
 * @return CV_32F image with src's channel count
 */
cv::Mat resize_bilinear_antialias(const cv::Mat& src, cv::Size size);

}  // namespace detail
}  // namespace xfeat
