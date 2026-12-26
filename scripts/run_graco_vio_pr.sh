#!/usr/bin/env bash
# Run from xfeat_hier_vpr after python/prepare_graco_vio_pr.py
set -euo pipefail
root=output/causal_pr_preview
out=$root/graco
mkdir -p "$out"
for n in 10 15 20 30; do
    log="$out/pr_nseq_$n.log"
    ./build/examples/jist_mixvpr_recall_example \
      --dataset-root "$root/graco_kf" --datasets ground-01 ground-02 ground-03 ground-04 ground-05 ground-06 \
      --pose-max-dt 0.02 --skip-unposed-images --n-skip 1 --n-seq "$n" \
      --positive-distance 5 --positive-yaw-degrees 30 --min-time-separation 30 --gt-sample-period 1 \
      --recall-tolerance 1 --temporal-match-tolerance 1 --max-sequences 0 \
      --jist-engine onnx_model/trt/JIST_r18_512_seqgem_frames_fp16.engine \
      --mixvpr-engine onnx_model/trt/mixvpr_resnet50_512d_fp16.engine \
      --salad-engine onnx_model/trt/dino_salad_512_32_544d_fp16.engine \
      --casevpr-backbone-engine onnx_model/trt/casevpr_322_backbone_fp16.engine \
      --casevpr-encoder-engine onnx_model/trt/casevpr_322_encoder_fp32.engine \
      --pr-best-match-per-robot --pr-causal --pr-threshold-count 60 \
      --pr-jist-threshold-min 0.4 --pr-jist-threshold-max 0.99 \
      --pr-mixvpr-threshold-min 0.2 --pr-mixvpr-threshold-max 0.9375 \
      --pr-salad-threshold-min 0 --pr-salad-threshold-max 0.95 \
      --pr-curve-csv "$out/pr_nseq_$n.csv" --gt-loops-csv "$out/ground_truth_loops_nseq_$n.csv" \
      --pr-detections-csv "$out/detections_nseq_$n.csv" > "$log" 2>&1 || { tail -25 "$log"; exit 1; }
    cmp "output/pr_all_graco_t1/ground_truth_loops_nseq_$n.csv" "$out/ground_truth_loops_nseq_$n.csv"
    echo "GrAco $n keyframes done"
done
