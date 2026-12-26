// Offline ORB/DBoW2 retrieval for R2.M5. Default to the causal communication replay.
// --all-pairs exports raw scores in manifest order for the precision-recall benchmark.
// Inputs are the ordered final frames of each complete group, one record per line.
#include <DBoW2/DBoW2.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <opencv2/core/ocl.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

struct Frame {
  std::string path;
  DBoW2::BowVector bow;
  int features = 0;
};
struct Sample {
  int robot, frame;
  int64_t ns, elapsed;
};

int main(int argc, char** argv) {
  const bool all_pairs = argc == 5 && std::string(argv[4]) == "--all-pairs";
  if (argc != 4 && !all_pairs)
    throw std::runtime_error("usage: campus_orb_bow ORBvoc.yml manifest.txt output_dir [--all-pairs]");
  cv::setNumThreads(1);
  cv::ocl::setUseOpenCL(false);
  std::ifstream input(argv[2]);
  std::map<int, std::vector<Sample>> groups;
  std::map<std::string, int> ids;
  std::vector<Frame> frames;
  int n, robot;
  int64_t ns, elapsed;
  std::string path;
  while (input >> n >> robot >> ns >> elapsed >> path) {
    auto [it, inserted] = ids.emplace(path, static_cast<int>(frames.size()));
    if (inserted) frames.push_back({path, {}, 0});
    groups[n].push_back({robot, it->second, ns, elapsed});
  }
  if (!input.eof() || frames.empty()) throw std::runtime_error("invalid or missing input");
  OrbVocabulary voc;
  voc.load(argv[1]);
  if (voc.empty() || voc.getScoringType() != DBoW2::L1_NORM || voc.getWeightingType() != DBoW2::TF_IDF)
    throw std::runtime_error("expected a TF-IDF vocabulary with L1 scoring");
  std::cerr << voc.size() << " words, " << frames.size() << " distinct images\n";
// Kimera-Multi/params/D455/LcdParams.yaml
#pragma omp parallel
  {
    auto orb = cv::ORB::create(700, 1.2f, 8, 31, 0, 2, cv::ORB::HARRIS_SCORE, 31, 20);
#pragma omp for schedule(dynamic, 4)
    for (int i = 0; i < static_cast<int>(frames.size()); ++i) {
      auto& f = frames[i];
      auto image = cv::imread(f.path, cv::IMREAD_GRAYSCALE);
      if (image.empty()) throw std::runtime_error("missing image " + f.path);
      cv::Mat desc;
      std::vector<cv::KeyPoint> keypoints;
      orb->detectAndCompute(image, cv::noArray(), keypoints, desc);
      std::vector<cv::Mat> words;
      f.features = desc.rows;
      for (int j = 0; j < desc.rows; ++j) words.push_back(desc.row(j));
      voc.transform(words, f.bow);
    }
  }
  std::ofstream queries(std::string(argv[3]) + "/queries.csv");
  std::ofstream matches;
  queries << "n_seq,robot,stamp_ns,features,words,prev_score\n" << std::setprecision(17);
  if (!all_pairs) {
    matches.open(std::string(argv[3]) + "/retrieval.csv");
    matches << "n_seq,later_robot,later_ns,earlier_robot,earlier_ns,bow_score,prev_score\n" << std::setprecision(17);
  }
  for (auto& [length, samples] : groups) {
    std::ofstream matrix;
    if (all_pairs) {
      matrix.open(std::string(argv[3]) + "/pairs_" + std::to_string(length) + ".f64", std::ios::binary);
      matrix.exceptions(std::ios::failbit | std::ios::badbit);
    } else {
      // Manifest ties are ordered by dataset and then frame index, as in the VPR sweep.
      std::stable_sort(samples.begin(), samples.end(), [](auto a, auto b) { return a.elapsed < b.elapsed; });
    }
    std::map<int, Sample> previous;
    std::map<DBoW2::WordId, std::vector<std::pair<int, double>>> postings;
    unsigned count = 0;
    for (int i = 0; i < static_cast<int>(samples.size()); ++i) {
      const auto& q = samples[i];
      const auto& f = frames[q.frame];
      double prev = 0;
      if (previous.count(q.robot)) prev = voc.score(f.bow, frames[previous.at(q.robot).frame].bow);
      queries << length << ',' << q.robot << ',' << q.ns << ',' << f.features << ',' << f.bow.size() << ',' << prev
              << '\n';
      // DBoW2 L1 on normalized TF-IDF vectors, evaluated only on shared words.
      std::vector<double> scores(i, 0.);
      for (auto [word, x] : f.bow) {
        auto& list = postings[word];
        for (auto [j, y] : list) scores[j] += -0.5 * (std::abs(x - y) - std::abs(x) - std::abs(y));
        list.emplace_back(i, x);
      }
      if (all_pairs) {
        // Strict lower triangle, including zero scores. The evaluator applies the 30 s exclusion.
        if (i > 0) {
          auto best = std::max_element(scores.begin(), scores.end());
          const auto& other = frames[samples[best - scores.begin()].frame];
          if (std::abs(voc.score(f.bow, other.bow) - *best) > 1e-12)
            throw std::runtime_error("DBoW2 score mismatch");
          matrix.write(reinterpret_cast<const char*>(scores.data()), i * sizeof(double));
          count += i;
        }
        previous[q.robot] = q;
        continue;
      }
      std::map<int, int> best;
      for (int j = 0; j < i; ++j) {
        int r = samples[j].robot;
        if (r == q.robot || scores[j] <= 0) continue;
        if (!best.count(r) || scores[j] > scores[best.at(r)]) best[r] = j;
      }
      for (auto [robot_id, j] : best) {
        auto m = samples[j];
        double exact = voc.score(f.bow, frames[m.frame].bow);
        if (std::abs(exact - scores[j]) > 1e-12) throw std::runtime_error("DBoW2 score mismatch");
        matches << length << ',' << q.robot << ',' << q.ns << ',' << robot_id << ',' << m.ns << ',' << exact << ','
                << prev << '\n';
        ++count;
      }
      previous[q.robot] = q;
    }
    std::cerr << length << ": " << samples.size() << " queries, " << count
              << (all_pairs ? " pair scores\n" : " positive best matches\n");
  }
  if (!queries || !matches) throw std::runtime_error("error writing output");
}
