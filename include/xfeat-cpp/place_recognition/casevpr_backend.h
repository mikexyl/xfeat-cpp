#pragma once

#include <deque>
#include <opencv2/core.hpp>
#include <optional>
#include <vector>

namespace xfeat {

/**
 * @brief C++ port of CaseVPR's sequence-to-frame back-end (seq_desc_adaptseq_v2).
 *
 * Mirrors seqBackEnd in thirdparty/CaseVPR/src/casevpr/backend.py for the
 * configuration of CaseVPR's evaluation (scripts/configs/batch_tests.json):
 * ds = 5, matching_K = 5, matching_KK = 4, stp_gap = 14, cosine distances and
 * dist_cos_thres = 1, so every frame is a keyframe.
 *
 * Each frame comes with its CaseVPR frame descriptor and, once the front-end
 * window is full, its sequence descriptor (CaseVprTRT::process_frame()). For a
 * query frame the back-end
 *
 * 1. retrieves the matching_K nearest reference sequence descriptors (L2), and
 * 2. runs AdaptSeq-V2 on the cosine-distance matrix between the database frames
 *    (rows) and the last ds query frames (columns): for every retrieved
 *    sequence it picks the cheapest cell of its block, extends a path through
 *    all ds columns that advances at most matching_KK - 1 rows per column, and
 *    returns the path with the lowest summed distance (tf_value).
 *
 * The difference matrix is maintained incrementally as upstream does, including
 * that a newly added database row stores half the cosine distance in the
 * columns present when it is added. That only affects the last ds reference rows
 * for the first queries of a two-traversal search.
 *
 * Two modes, as in the repository's CaseVPR evaluation
 * (python/eval_casevpr_seq2frame.py):
 *
 * - two-traversal (set_reference() first): CaseVPR's scripts/eval.py flow. The
 *   reference traversal is the database and every add_frame() is a query frame.
 *   Searching starts with the ds-th query frame.
 * - online (no reference): every frame is added to the database and queried
 *   against database frames at least Params::min_time_separation seconds older,
 *   and older than CaseVPR's own exclusion of the latest 3 * ds sequences.
 */
class CaseVprBackend {
 public:
  struct Params {
    int ds = 5;                         ///< query frames per search (difference-matrix columns)
    int seq_length = 5;                 ///< front-end window length (CaseNet seq_len)
    int matching_k = 5;                 ///< retrieved sequences (candidate start blocks)
    int matching_kk = 4;                ///< AdaptSeq-V2 row neighbourhood per column step
    int stp_gap = 14;                   ///< enters the minimum database size, as upstream
    double min_time_separation = 30.0;  ///< online mode: seconds between query and database frames
  };

  struct Match {
    int query_index = -1;      ///< frame index in the query traversal (online: the traversal)
    int reference_index = -1;  ///< matched frame index in the reference traversal (online: the traversal)
    float tf_value = 0.0f;     ///< summed cosine distance along the path; lower is better, in [0, 2 * ds]
    std::vector<int> path;     ///< matched database frame per query column, oldest query frame first
  };

  CaseVprBackend();
  explicit CaseVprBackend(const Params& params);

  /**
   * @brief Use a reference traversal as the database (two-traversal mode).
   *
   * @param frame_descriptors    1 x D frame descriptor per reference frame
   * @param sequence_descriptors 1 x D sequence descriptor per reference frame, empty
   *                             for the first seq_length - 1 frames
   */
  void set_reference(const std::vector<cv::Mat>& frame_descriptors, const std::vector<cv::Mat>& sequence_descriptors);

  /**
   * @brief Add the next frame and search for a match.
   *
   * @param frame_descriptor    1 x D CaseVPR frame descriptor
   * @param sequence_descriptor 1 x D sequence descriptor, empty until the front-end window is full
   * @param timestamp           seconds; only used in online mode, must not decrease
   */
  std::optional<Match> add_frame(const cv::Mat& frame_descriptor, const cv::Mat& sequence_descriptor, double timestamp);

  /// Forget all frames and leave two-traversal mode.
  void reset();

  /// Benchmark score of a match: mean cosine similarity along the path.
  double score(const Match& match) const { return 1.0 - static_cast<double>(match.tf_value) / params_.ds; }

  const Params& params() const { return params_; }

 private:
  Params params_;
  bool reference_mode_ = false;
  int descriptor_dim_ = 0;

  // seqBackEnd state (names follow backend.py).
  std::deque<cv::Mat> vectors_cache_;  // last ds frame descriptors: the query columns
  cv::Mat database_;                   // vectors_database, one row per frame
  std::vector<float> database_norms_;
  std::deque<std::vector<float>> difference_columns_;  // D, one vector per query column
  bool difference_ready_ = false;
  std::vector<cv::Mat> seq_vectors_;
  std::vector<int> seq_to_row_;  // seqID_to_imgID
  int seq_search_range_ = 0;     // reference sequences (two-traversal mode)
  int frame_count_ = 0;          // idx
  int local_count_ = 0;          // local_idx: frames since set_reference()
  std::optional<int> search_range_;
  bool fix_search_range_ = false;
  bool do_search_ = true;
  std::vector<double> frame_times_;  // online mode, per database row

  int difference_rows() const;
  float difference(int row, int column) const { return difference_columns_[column][row]; }
  void push_database_row(const cv::Mat& descriptor);
  void push_sequence(const cv::Mat& descriptor, int row);
  void initialize_difference_matrix();
  void update_difference_matrix();
  bool retrieve_sequences(std::vector<int>& rows, int& search_limit) const;
  std::optional<Match> search(int search_limit, const std::vector<int>& retrieved_rows) const;
  std::vector<int> nearest_sequences(int sequence_count) const;
  void check_descriptor(const cv::Mat& descriptor, const char* label);
};

}  // namespace xfeat
