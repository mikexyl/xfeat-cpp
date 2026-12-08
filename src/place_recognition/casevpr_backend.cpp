#include "xfeat-cpp/place_recognition/casevpr_backend.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>

namespace xfeat {
namespace {

float rowNorm(const cv::Mat& row) { return static_cast<float>(cv::norm(row, cv::NORM_L2)); }

// Cosine distance as backend.py computes it with torch: 1 - dot / (|a| |b|), in float.
float cosineDistance(double dot, float norm_a, float norm_b) {
  return 1.0f - static_cast<float>(dot) / (norm_a * norm_b);
}

// dots[r] = rows.row(r) . query for r < count.
std::vector<double> dotRows(const cv::Mat& rows, int count, const cv::Mat& query) {
  std::vector<double> dots(static_cast<size_t>(count));
  cv::parallel_for_(cv::Range(0, count), [&](const cv::Range& range) {
    for (int r = range.start; r < range.end; ++r) dots[r] = rows.row(r).dot(query);
  });
  return dots;
}

}  // namespace

CaseVprBackend::CaseVprBackend() : CaseVprBackend(Params()) {}

CaseVprBackend::CaseVprBackend(const Params& params) : params_(params) {
  if (params_.ds < 1 || params_.seq_length < 1 || params_.seq_length > params_.ds) {
    throw std::invalid_argument("CaseVprBackend requires 1 <= seq_length <= ds");
  }
  if (params_.matching_k < 1 || params_.matching_kk < 1 || params_.stp_gap < 0) {
    throw std::invalid_argument("CaseVprBackend requires matching_k >= 1, matching_kk >= 1 and stp_gap >= 0");
  }
  if (!(params_.min_time_separation >= 0.0)) {
    throw std::invalid_argument("CaseVprBackend requires a non-negative min_time_separation");
  }
}

void CaseVprBackend::reset() { *this = CaseVprBackend(params_); }

void CaseVprBackend::check_descriptor(const cv::Mat& descriptor, const char* label) {
  if (descriptor.type() != CV_32F || descriptor.rows != 1 || descriptor.cols < 1) {
    throw std::invalid_argument(std::string("CaseVprBackend: ") + label + " must be a 1 x D CV_32F row");
  }
  if (!cv::checkRange(descriptor) || cv::norm(descriptor, cv::NORM_L2) == 0.0) {
    throw std::invalid_argument(std::string("CaseVprBackend: ") + label + " must be finite and non-zero");
  }
  if (descriptor_dim_ == 0) descriptor_dim_ = descriptor.cols;
  if (descriptor.cols != descriptor_dim_) {
    throw std::invalid_argument(std::string("CaseVprBackend: ") + label + " has " + std::to_string(descriptor.cols) +
                                " values, expected " + std::to_string(descriptor_dim_));
  }
}

int CaseVprBackend::difference_rows() const {
  return difference_columns_.empty() ? 0 : static_cast<int>(difference_columns_.front().size());
}

void CaseVprBackend::push_database_row(const cv::Mat& descriptor) {
  database_.push_back(descriptor);
  database_norms_.push_back(rowNorm(descriptor));
}

void CaseVprBackend::push_sequence(const cv::Mat& descriptor, int row) {
  if (row < params_.seq_length - 1) {
    throw std::invalid_argument("CaseVprBackend: a sequence descriptor needs seq_length frames of its traversal");
  }
  seq_vectors_.push_back(descriptor.clone());
  seq_to_row_.push_back(row);
}

void CaseVprBackend::set_reference(const std::vector<cv::Mat>& frame_descriptors,
                                   const std::vector<cv::Mat>& sequence_descriptors) {
  if (frame_descriptors.size() != sequence_descriptors.size()) {
    throw std::invalid_argument(
        "CaseVprBackend::set_reference needs one (possibly empty) sequence descriptor per frame");
  }
  if (frame_descriptors.size() <= static_cast<size_t>(params_.ds)) {
    throw std::invalid_argument("CaseVprBackend::set_reference needs more than ds reference frames");
  }
  reset();
  reference_mode_ = true;
  const int count = static_cast<int>(frame_descriptors.size());
  // State after CaseVPR's first loop and loadCheckpoint(seperate_ds=True): the last
  // ds frames are the query columns (vectors_cache), the others the database rows.
  for (int k = 0; k < count; ++k) {
    check_descriptor(frame_descriptors[k], "reference frame descriptor");
    if (k < count - params_.ds) {
      push_database_row(frame_descriptors[k]);
    } else {
      vectors_cache_.push_back(frame_descriptors[k].clone());
    }
    if (!sequence_descriptors[k].empty()) {
      check_descriptor(sequence_descriptors[k], "reference sequence descriptor");
      push_sequence(sequence_descriptors[k], k);
    }
  }
  frame_count_ = count;
  local_count_ = 0;
  seq_search_range_ = static_cast<int>(seq_vectors_.size());
  // The reference is only searched from the ds-th query frame on (seperate_ds).
  do_search_ = false;
  initialize_difference_matrix();
}

void CaseVprBackend::initialize_difference_matrix() {
  // backend.py __getDifferenceMatrix(vectors_cache, vectors_database).
  const int rows = database_.rows;
  difference_columns_.clear();
  for (const cv::Mat& query : vectors_cache_) {
    const float query_norm = rowNorm(query);
    const std::vector<double> dots = dotRows(database_, rows, query);
    std::vector<float> column(static_cast<size_t>(rows));
    for (int r = 0; r < rows; ++r) column[r] = cosineDistance(dots[r], database_norms_[r], query_norm);
    difference_columns_.push_back(std::move(column));
  }
  difference_ready_ = true;
}

void CaseVprBackend::update_difference_matrix() {
  // backend.py __updateDifferenceMatrix(vectors_cache, vectors_database, replace_mode=False).
  const int rows = difference_rows();
  const bool no_row_added = fix_search_range_ && rows == *search_range_;
  const int column_rows = no_row_added ? *search_range_ : database_.rows - 1;
  if (column_rows != rows) {
    throw std::logic_error("CaseVprBackend: difference matrix and database are out of sync");
  }

  // Shift out the oldest query column and add the newest query frame.
  const cv::Mat& query = vectors_cache_.back();
  const float query_norm = rowNorm(query);
  const std::vector<double> dots = dotRows(database_, column_rows, query);
  std::vector<float> column(static_cast<size_t>(column_rows));
  for (int r = 0; r < column_rows; ++r) column[r] = cosineDistance(dots[r], database_norms_[r], query_norm);
  difference_columns_.pop_front();
  difference_columns_.push_back(std::move(column));

  if (!no_row_added) {
    // Add the newest database frame as a row. Upstream halves the new row's
    // distances (new_row = new_row / 2); kept for parity with CaseVPR.
    const int last = database_.rows - 1;
    const cv::Mat row = database_.row(last);
    for (size_t c = 0; c < vectors_cache_.size(); ++c) {
      const float distance =
          cosineDistance(row.dot(vectors_cache_[c]), database_norms_[last], rowNorm(vectors_cache_[c]));
      difference_columns_[c].push_back(distance / 2.0f);
    }
  }
}

std::vector<int> CaseVprBackend::nearest_sequences(int sequence_count) const {
  // faiss IndexFlatL2 search of the newest sequence descriptor.
  const cv::Mat& query = seq_vectors_.back();
  std::vector<double> distances(static_cast<size_t>(sequence_count));
  cv::parallel_for_(cv::Range(0, sequence_count), [&](const cv::Range& range) {
    for (int i = range.start; i < range.end; ++i) distances[i] = cv::norm(seq_vectors_[i], query, cv::NORM_L2SQR);
  });
  std::vector<int> order(static_cast<size_t>(sequence_count));
  std::iota(order.begin(), order.end(), 0);
  const int k = std::min(params_.matching_k, sequence_count);
  std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int a, int b) {
    return distances[a] < distances[b] || (distances[a] == distances[b] && a < b);
  });
  order.resize(static_cast<size_t>(k));
  return order;
}

bool CaseVprBackend::retrieve_sequences(std::vector<int>& rows, int& search_limit) const {
  if (seq_to_row_.empty() || seq_to_row_.back() != frame_count_ - 1) {
    throw std::invalid_argument(
        "CaseVprBackend::add_frame needs a sequence descriptor for every frame once the front-end window is full");
  }
  int sequence_count = 0;
  if (reference_mode_) {
    // __searchSeqDesc, fix_search_range branch: reference sequences only.
    sequence_count = seq_search_range_;
    search_limit = *search_range_;
  } else {
    // Online mode with the time-based exclusion of python/eval_casevpr_seq2frame.py:
    // database rows at least min_time_separation older than the query, never one
    // of the last ds rows, and sequences outside CaseVPR's latest-3*ds exclusion.
    const int row_count = database_.rows;
    const double query_time = frame_times_.back();
    int eligible_rows = static_cast<int>(std::upper_bound(frame_times_.begin(),
                                                          frame_times_.begin() + row_count,
                                                          query_time - params_.min_time_separation) -
                                         frame_times_.begin());
    eligible_rows = std::min(eligible_rows, row_count - params_.ds);
    const int official_limit = static_cast<int>(seq_vectors_.size()) - 3 * params_.ds;
    while (sequence_count < official_limit && seq_to_row_[sequence_count] < eligible_rows) ++sequence_count;
    // Same minimum size as seqBackEnd.isDready(), applied to the searchable rows.
    const int minimum_rows = params_.stp_gap * params_.matching_k + 2 * params_.ds + 14;
    if (eligible_rows <= minimum_rows) return false;
    search_limit = eligible_rows;
  }
  if (sequence_count < params_.matching_k) return false;
  rows.clear();
  for (const int sequence : nearest_sequences(sequence_count)) rows.push_back(seq_to_row_[sequence]);
  return true;
}

std::optional<CaseVprBackend::Match> CaseVprBackend::search(int search_limit,
                                                            const std::vector<int>& retrieved_rows) const {
  // backend.py __seq_desc_adaptseq_v2 with retrieved_img_indices_seq.
  const int ds = params_.ds;
  const int window = params_.seq_length;
  const int neighbourhood = params_.matching_kk;
  const size_t candidates = retrieved_rows.size();
  std::vector<std::vector<int>> paths(candidates, std::vector<int>(static_cast<size_t>(ds), 0));
  std::vector<float> scores(candidates, 0.0f);

  // First minimum of column `column` over rows [first, last).
  const auto argmin_rows = [&](int first, int last, int column) {
    int best = first;
    for (int row = first + 1; row < last; ++row) {
      if (difference(row, column) < difference(best, column)) best = row;
    }
    return best;
  };

  for (size_t i = 0; i < candidates; ++i) {
    // Cheapest cell of the retrieved sequence's block: its seq_length frames
    // against the last seq_length query columns.
    const int block_end = retrieved_rows[i] + 1;
    const int block_start = block_end - window;
    if (block_start < 0 || block_end > search_limit) {
      throw std::logic_error("CaseVprBackend: retrieved sequence block is outside the searchable rows");
    }
    int start_row = -1;
    int start_column = -1;
    float start_value = std::numeric_limits<float>::infinity();
    for (int row = block_start; row < block_end; ++row) {
      int column = ds - window;
      for (int c = column + 1; c < ds; ++c) {
        if (difference(row, c) < difference(row, column)) column = c;
      }
      if (difference(row, column) < start_value) {
        start_value = difference(row, column);
        start_row = row;
        start_column = column;
      }
    }

    std::vector<int>& path = paths[i];
    float& score = scores[i];
    path[start_column] = start_row;
    score = difference(start_row, start_column);
    // Backwards: each earlier query column matches one of the matching_kk rows up to the next match.
    for (int j = start_column; j > 0; --j) {
      path[j - 1] = argmin_rows(std::max(0, path[j] + 1 - neighbourhood), path[j] + 1, j - 1);
      score += difference(path[j - 1], j - 1);
    }
    // Forwards: each later query column matches one of the matching_kk rows from the previous match.
    for (int j = start_column; j < ds - 1; ++j) {
      path[j + 1] = argmin_rows(path[j], std::min(path[j] + neighbourhood, search_limit), j + 1);
      score += difference(path[j + 1], j + 1);
    }
  }
  if (candidates == 0) return std::nullopt;
  const size_t best = static_cast<size_t>(std::min_element(scores.begin(), scores.end()) - scores.begin());
  Match match;
  match.tf_value = scores[best];
  match.path = paths[best];
  match.reference_index = match.path.back();
  return match;
}

std::optional<CaseVprBackend::Match> CaseVprBackend::add_frame(const cv::Mat& frame_descriptor,
                                                               const cv::Mat& sequence_descriptor,
                                                               double timestamp) {
  check_descriptor(frame_descriptor, "frame descriptor");
  if (!sequence_descriptor.empty()) check_descriptor(sequence_descriptor, "sequence descriptor");
  if (!reference_mode_ && !frame_times_.empty() && timestamp < frame_times_.back()) {
    throw std::invalid_argument("CaseVprBackend::add_frame timestamps must not decrease");
  }

  // LoopDetector.__callback: with seperate_ds the search starts at the ds-th query
  // frame, over the reference rows only.
  if (reference_mode_ && local_count_ == params_.ds - 1) {
    search_range_ = database_.rows + 1;
    fix_search_range_ = true;
    do_search_ = true;
  }

  // seqBackEnd.addKeyFrame for a keyframe.
  ++frame_count_;
  ++local_count_;
  vectors_cache_.push_back(frame_descriptor.clone());
  if (!sequence_descriptor.empty()) {
    const int traversal_frames = reference_mode_ ? local_count_ : frame_count_;
    if (traversal_frames < params_.seq_length) {
      throw std::invalid_argument("CaseVprBackend: a sequence descriptor needs seq_length frames of its traversal");
    }
    push_sequence(sequence_descriptor, frame_count_ - 1);
  }
  if (!reference_mode_) frame_times_.push_back(timestamp);

  if (vectors_cache_.size() <= static_cast<size_t>(params_.ds)) return std::nullopt;
  const bool first_row = database_.empty();
  push_database_row(vectors_cache_.front());
  vectors_cache_.pop_front();
  if (first_row) return std::nullopt;
  if (database_.rows < 3 * params_.ds) return std::nullopt;  // min_search_range + nosearch_range
  if (!do_search_) {
    update_difference_matrix();
    return std::nullopt;
  }

  // __search: sequence retrieval, then the difference matrix update and AdaptSeq-V2.
  std::vector<int> retrieved_rows;
  int search_limit = 0;
  const bool retrieved = retrieve_sequences(retrieved_rows, search_limit);
  if (difference_ready_) {
    update_difference_matrix();
  } else {
    initialize_difference_matrix();
  }
  if (!retrieved) return std::nullopt;
  if (difference_rows() <= params_.stp_gap * params_.matching_k + 2 * params_.ds + 14) return std::nullopt;

  auto match = search(search_limit, retrieved_rows);
  if (match) match->query_index = (reference_mode_ ? local_count_ : frame_count_) - 1;
  return match;
}

}  // namespace xfeat
