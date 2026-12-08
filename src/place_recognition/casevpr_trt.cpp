#include "xfeat-cpp/place_recognition/casevpr_trt.h"

#ifdef HAVE_TENSORRT

#include <algorithm>
#include <cstring>
#include <iterator>
#include <limits>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

#include "xfeat-cpp/place_recognition/detail/antialias_resize.h"
#include "xfeat-cpp/tensorrt/detail/trt_engine.h"

namespace xfeat {
namespace {

int checkedDimension(int64_t value, const std::string& label) {
  if (value <= 0 || value > std::numeric_limits<int>::max()) {
    throw std::runtime_error("CaseVprTRT engine has an invalid " + label + " dimension");
  }
  return static_cast<int>(value);
}

void requireFloat(const trt_detail::Engine& engine, const std::string& name) {
  if (engine.tensor_type(name) != trt_detail::DataType::kFloat32) {
    throw std::runtime_error("CaseVprTRT requires float32 engine I/O; " + name + " is not");
  }
}

void normalizeRows(cv::Mat& rows) {
  for (int row = 0; row < rows.rows; ++row) {
    cv::Mat descriptor = rows.row(row);
    const double norm = cv::norm(descriptor, cv::NORM_L2);
    if (norm > 1e-12) descriptor /= norm;
  }
}

cv::Mat toMat(const trt_detail::OutputTensor& output, int rows, int cols, const std::string& label) {
  if (output.type != trt_detail::DataType::kFloat32 ||
      output.element_count() != static_cast<size_t>(rows) * static_cast<size_t>(cols)) {
    throw std::runtime_error("CaseVprTRT " + label + " output has an unexpected type or size");
  }
  cv::Mat mat(rows, cols, CV_32F);
  std::memcpy(mat.ptr<float>(), output.bytes.data(), output.bytes.size());
  return mat;
}

}  // namespace

CaseVprTRT::CaseVprTRT(const Params& params)
    : backbone_(std::make_unique<trt_detail::Engine>(params.model_path, params.verbose)),
      encoder_(std::make_unique<trt_detail::Engine>(params.encoder_model_path, params.verbose)),
      img_height_(params.img_height),
      img_width_(params.img_width),
      normalize_output_(params.normalize_output) {
  // Backbone: images [N, 3, H, W] -> tokens [N, 14, 768].
  if (backbone_->input_names().size() != 1 || backbone_->output_names().size() != 1) {
    throw std::runtime_error("CaseVprTRT backbone engine must have one input and one output");
  }
  image_input_name_ = backbone_->input_names().front();
  tokens_output_name_ = backbone_->output_names().front();
  requireFloat(*backbone_, image_input_name_);
  requireFloat(*backbone_, tokens_output_name_);
  const auto image_shape = backbone_->tensor_shape(image_input_name_);
  const auto tokens_shape = backbone_->tensor_shape(tokens_output_name_);
  if (image_shape.size() != 4 || image_shape[1] != 3 || tokens_shape.size() != 3) {
    throw std::runtime_error("CaseVprTRT backbone must map [N, 3, H, W] images to [N, tokens, dim]");
  }
  if (checkedDimension(image_shape[2], "image height") != img_height_ ||
      checkedDimension(image_shape[3], "image width") != img_width_) {
    throw std::runtime_error("CaseVprTRT backbone image size does not match the configured size");
  }
  tokens_per_frame_ = checkedDimension(tokens_shape[1], "tokens per frame");
  token_dim_ = checkedDimension(tokens_shape[2], "token");
  if (backbone_->min_input_shape(image_input_name_)[0] > 1) {
    throw std::runtime_error("CaseVprTRT backbone must accept a batch of one image");
  }
  max_batch_ = checkedDimension(backbone_->max_input_shape(image_input_name_)[0], "maximum batch");

  // Encoder: tokens [N, 14, 768] -> frame descriptors [N, D] and sequence descriptor [1, D].
  if (encoder_->input_names().size() != 1 || encoder_->output_names().size() != 2) {
    throw std::runtime_error("CaseVprTRT encoder engine must have one input and two outputs");
  }
  tokens_input_name_ = encoder_->input_names().front();
  for (const auto& name : encoder_->output_names()) {
    const auto shape = encoder_->tensor_shape(name);
    if (shape.size() == 2 && shape[0] == 1) {
      sequence_output_name_ = name;
    } else if (shape.size() == 2 && shape[0] == -1) {
      frame_output_name_ = name;
    }
  }
  if (frame_output_name_.empty() || sequence_output_name_.empty()) {
    throw std::runtime_error("CaseVprTRT encoder outputs must be [N, D] frame and [1, D] sequence descriptors");
  }
  for (const auto& name : {tokens_input_name_, frame_output_name_, sequence_output_name_}) {
    requireFloat(*encoder_, name);
  }
  const auto encoder_tokens = encoder_->tensor_shape(tokens_input_name_);
  if (encoder_tokens.size() != 3 || encoder_tokens[1] != tokens_per_frame_ || encoder_tokens[2] != token_dim_) {
    throw std::runtime_error("CaseVprTRT encoder input does not match the backbone tokens");
  }
  if (encoder_->min_input_shape(tokens_input_name_)[0] != 1) {
    throw std::runtime_error("CaseVprTRT encoder must accept a window of one frame (single-image mode)");
  }
  seq_length_ = checkedDimension(encoder_->max_input_shape(tokens_input_name_)[0], "window length");
  descriptor_dim_ = checkedDimension(encoder_->tensor_shape(sequence_output_name_)[1], "descriptor");
  if (descriptor_dim_ != tokens_per_frame_ * token_dim_ ||
      encoder_->tensor_shape(frame_output_name_)[1] != descriptor_dim_) {
    throw std::runtime_error("CaseVprTRT encoder descriptors must be the flattened frame tokens");
  }
}

CaseVprTRT::~CaseVprTRT() = default;

void CaseVprTRT::preprocess_into(const cv::Mat& image, float* tensor) const {
  if (image.empty()) throw std::invalid_argument("CaseVprTRT input image is empty");
  if (image.depth() != CV_8U) throw std::invalid_argument("CaseVprTRT input image must be 8-bit");
  cv::Mat rgb;
  if (image.channels() == 1) {
    cv::cvtColor(image, rgb, cv::COLOR_GRAY2RGB);
  } else if (image.channels() == 3) {
    cv::cvtColor(image, rgb, cv::COLOR_BGR2RGB);
  } else {
    throw std::invalid_argument("CaseVprTRT input image must have one or three channels");
  }
  const cv::Mat resized = detail::resize_bilinear_antialias(rgb, cv::Size(img_width_, img_height_));

  // CaseVPR input_transform: x / 255, then (x - mean) / std, planar CHW.
  static constexpr float kMean[] = {0.485f, 0.456f, 0.406f};
  static constexpr float kStdDev[] = {0.229f, 0.224f, 0.225f};
  const size_t plane = static_cast<size_t>(img_height_) * img_width_;
  for (int y = 0; y < img_height_; ++y) {
    const float* row = resized.ptr<float>(y);
    for (int x = 0; x < img_width_; ++x) {
      const size_t offset = static_cast<size_t>(y) * img_width_ + x;
      for (int c = 0; c < 3; ++c) {
        tensor[c * plane + offset] = (row[3 * x + c] / 255.0f - kMean[c]) / kStdDev[c];
      }
    }
  }
}

std::vector<cv::Mat> CaseVprTRT::run_backbone(const std::vector<cv::Mat>& images, size_t begin, size_t end) {
  const size_t batch = end - begin;
  const size_t image_values = 3 * static_cast<size_t>(img_height_) * img_width_;
  std::vector<float> input(batch * image_values);
  cv::parallel_for_(cv::Range(0, static_cast<int>(batch)), [&](const cv::Range& range) {
    for (int i = range.start; i < range.end; ++i) {
      preprocess_into(images[begin + i], input.data() + static_cast<size_t>(i) * image_values);
    }
  });
  const std::vector<int64_t> shape = {static_cast<int64_t>(batch), 3, img_height_, img_width_};
  const auto outputs =
      backbone_->run({trt_detail::InputTensor{image_input_name_, shape, input.data(), input.size() * sizeof(float)}});
  const auto& output = trt_detail::find_output(outputs, tokens_output_name_);
  const cv::Mat all = toMat(output, static_cast<int>(batch) * tokens_per_frame_, token_dim_, "tokens");
  std::vector<cv::Mat> tokens;
  tokens.reserve(batch);
  for (size_t i = 0; i < batch; ++i) {
    tokens.push_back(
        all.rowRange(static_cast<int>(i) * tokens_per_frame_, static_cast<int>(i + 1) * tokens_per_frame_).clone());
  }
  return tokens;
}

std::vector<cv::Mat> CaseVprTRT::extract_tokens(const std::vector<cv::Mat>& images) {
  std::vector<cv::Mat> tokens;
  tokens.reserve(images.size());
  for (size_t begin = 0; begin < images.size(); begin += static_cast<size_t>(max_batch_)) {
    const size_t end = std::min(images.size(), begin + static_cast<size_t>(max_batch_));
    auto batch = run_backbone(images, begin, end);
    std::move(batch.begin(), batch.end(), std::back_inserter(tokens));
  }
  return tokens;
}

cv::Mat CaseVprTRT::extract_tokens(const cv::Mat& image) { return extract_tokens(std::vector<cv::Mat>{image}).front(); }

CaseVprTRT::InferenceResult CaseVprTRT::encode(const std::vector<cv::Mat>& tokens) {
  if (tokens.empty() || tokens.size() > static_cast<size_t>(seq_length_)) {
    throw std::invalid_argument("CaseVprTRT::encode expects 1.." + std::to_string(seq_length_) + " frames, got " +
                                std::to_string(tokens.size()));
  }
  const size_t frame_values = static_cast<size_t>(tokens_per_frame_) * token_dim_;
  std::vector<float> input(tokens.size() * frame_values);
  for (size_t i = 0; i < tokens.size(); ++i) {
    const cv::Mat& frame = tokens[i];
    if (frame.type() != CV_32F || frame.rows != tokens_per_frame_ || frame.cols != token_dim_) {
      throw std::invalid_argument("CaseVprTRT::encode expects CV_32F tokens of size " +
                                  std::to_string(tokens_per_frame_) + " x " + std::to_string(token_dim_));
    }
    const cv::Mat contiguous = frame.isContinuous() ? frame : frame.clone();
    std::memcpy(input.data() + i * frame_values, contiguous.ptr<float>(), frame_values * sizeof(float));
  }
  const int frames = static_cast<int>(tokens.size());
  const std::vector<int64_t> shape = {frames, tokens_per_frame_, token_dim_};
  const auto outputs =
      encoder_->run({trt_detail::InputTensor{tokens_input_name_, shape, input.data(), input.size() * sizeof(float)}});
  InferenceResult result;
  result.frame_descriptors =
      toMat(trt_detail::find_output(outputs, frame_output_name_), frames, descriptor_dim_, "frame descriptor");
  result.sequence_descriptor =
      toMat(trt_detail::find_output(outputs, sequence_output_name_), 1, descriptor_dim_, "sequence descriptor");
  if (normalize_output_) {
    // The engine already normalizes; renormalizing in float32 removes any FP16 drift.
    normalizeRows(result.frame_descriptors);
    normalizeRows(result.sequence_descriptor);
  }
  return result;
}

CaseVprTRT::InferenceResult CaseVprTRT::infer_with_frame_descriptors(const std::vector<cv::Mat>& images) {
  if (images.empty() || images.size() > static_cast<size_t>(seq_length_)) {
    throw std::invalid_argument("CaseVprTRT expects 1.." + std::to_string(seq_length_) + " images, got " +
                                std::to_string(images.size()));
  }
  return encode(extract_tokens(images));
}

cv::Mat CaseVprTRT::infer(const std::vector<cv::Mat>& images) {
  if (images.size() != static_cast<size_t>(seq_length_)) {
    throw std::invalid_argument("CaseVprTRT expected " + std::to_string(seq_length_) + " images, got " +
                                std::to_string(images.size()));
  }
  return infer_with_frame_descriptors(images).sequence_descriptor;
}

cv::Mat CaseVprTRT::infer(const cv::Mat& image) { return encode({extract_tokens(image)}).frame_descriptors; }

CaseVprTRT::FrameDescriptors CaseVprTRT::process_frame(const cv::Mat& image) {
  return process_frame_tokens(extract_tokens(image));
}

CaseVprTRT::FrameDescriptors CaseVprTRT::process_frame_tokens(const cv::Mat& tokens) {
  token_window_.push_back(tokens);
  if (token_window_.size() > static_cast<size_t>(seq_length_)) token_window_.pop_front();

  FrameDescriptors result;
  if (token_window_.size() < static_cast<size_t>(seq_length_)) {
    // CaseVPR's LoopDetector encodes a frame on its own until seq_length - 1
    // earlier frames are available.
    result.frame_descriptor = encode({tokens}).frame_descriptors;
    return result;
  }
  const InferenceResult window = encode(std::vector<cv::Mat>(token_window_.begin(), token_window_.end()));
  result.frame_descriptor = window.frame_descriptors.row(seq_length_ - 1).clone();
  result.sequence_descriptor = window.sequence_descriptor;
  return result;
}

}  // namespace xfeat

#endif  // HAVE_TENSORRT
