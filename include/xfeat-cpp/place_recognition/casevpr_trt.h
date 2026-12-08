#pragma once

#ifdef HAVE_TENSORRT

#include <deque>
#include <memory>
#include <opencv2/core.hpp>
#include <string>
#include <vector>

#include "xfeat-cpp/place_recognition/place_recognizer.h"

namespace xfeat {
namespace trt_detail {
class Engine;
}

/**
 * @brief Native TensorRT port of the CaseVPR CaseNet encoder (hvpr_casevpr_322).
 *
 * CaseNet runs in two stages, each a TensorRT engine built from
 * python/export_casevpr_to_onnx.py:
 *
 * 1. backbone (Params::model_path): DINOv2 ViT-B/14 with CricaVPR adapters, then
 *    GeM pooling over 13 fixed regions. Every image becomes 14 x 768 tokens.
 * 2. encoder (Params::encoder_model_path): a 2-layer transformer that attends
 *    across the frames of a window (1..seq_length frames). It returns one
 *    L2-normalized 10752-D descriptor per frame and the L2-normalized mean as the
 *    sequence descriptor.
 *
 * A window of one frame is CaseVPR's single-image mode.
 *
 * process_frame() is CaseVPR's streaming front-end (LoopDetector): until
 * seq_length frames have been seen, a frame gets its single-image descriptor and
 * no sequence descriptor; afterwards the window is the last seq_length frames, the
 * frame descriptor is that of the newest frame and the sequence descriptor is the
 * window's. Tokens of earlier frames are cached, so each frame runs the backbone
 * once (the official Python front-end reruns it on the whole window).
 *
 * Images are BGR (or grayscale). Preprocessing reproduces CaseVPR's
 * input_transform: RGB, PyTorch antialiased bilinear resize to the engine input,
 * /255, ImageNet mean/std.
 */
class CaseVprTRT : public PlaceRecognizer {
 public:
  struct Params : PlaceRecognizer::Params {
    Params() {
      img_height = 322;
      img_width = 322;
    }
    /// Cross-frame encoder engine; PlaceRecognizer::Params::model_path is the backbone engine.
    std::string encoder_model_path;
    bool verbose = false;
  };

  struct InferenceResult {
    cv::Mat sequence_descriptor;  ///< 1 x descriptor_dim, CV_32F
    cv::Mat frame_descriptors;    ///< frames x descriptor_dim, CV_32F
  };

  struct FrameDescriptors {
    cv::Mat frame_descriptor;     ///< 1 x descriptor_dim, CV_32F
    cv::Mat sequence_descriptor;  ///< 1 x descriptor_dim, CV_32F; empty until seq_length frames were seen
  };

  explicit CaseVprTRT(const Params& params);
  ~CaseVprTRT() override;

  /// Sequence descriptor of exactly seq_length images (oldest first).
  cv::Mat infer(const std::vector<cv::Mat>& images) override;

  /// Single-image descriptor (CaseVPR's single_img mode, a window of one frame).
  cv::Mat infer(const cv::Mat& image) override;

  /// Frame and sequence descriptors of a window of 1..seq_length images (oldest first).
  InferenceResult infer_with_frame_descriptors(const std::vector<cv::Mat>& images);

  /// Backbone stage: 14 x 768 tokens (CV_32F) per image, batched up to get_max_batch().
  cv::Mat extract_tokens(const cv::Mat& image);
  std::vector<cv::Mat> extract_tokens(const std::vector<cv::Mat>& images);

  /// Encoder stage: descriptors of a window of 1..seq_length token matrices (oldest first).
  InferenceResult encode(const std::vector<cv::Mat>& tokens);

  /// Streaming front-end; see the class description.
  FrameDescriptors process_frame(const cv::Mat& image);
  /// process_frame() for tokens already returned by extract_tokens().
  FrameDescriptors process_frame_tokens(const cv::Mat& tokens);
  /// Start a new traversal for process_frame().
  void reset_stream() { token_window_.clear(); }

  int get_seq_length() const override { return seq_length_; }
  int get_descriptor_dim() const override { return descriptor_dim_; }
  int get_tokens_per_frame() const { return tokens_per_frame_; }
  int get_token_dim() const { return token_dim_; }
  int get_max_batch() const { return max_batch_; }
  int get_img_height() const { return img_height_; }
  int get_img_width() const { return img_width_; }

 private:
  std::unique_ptr<trt_detail::Engine> backbone_;
  std::unique_ptr<trt_detail::Engine> encoder_;
  std::string image_input_name_;
  std::string tokens_output_name_;
  std::string tokens_input_name_;
  std::string frame_output_name_;
  std::string sequence_output_name_;
  int img_height_ = 0;
  int img_width_ = 0;
  int max_batch_ = 0;
  int seq_length_ = 0;
  int tokens_per_frame_ = 0;
  int token_dim_ = 0;
  int descriptor_dim_ = 0;
  bool normalize_output_ = true;
  std::deque<cv::Mat> token_window_;

  void preprocess_into(const cv::Mat& image, float* tensor) const;
  std::vector<cv::Mat> run_backbone(const std::vector<cv::Mat>& images, size_t begin, size_t end);
};

}  // namespace xfeat

#endif  // HAVE_TENSORRT
