#!/usr/bin/env bash
# From the repository root, export all frame choices for the two paper protocols.
set -euo pipefail
out=output/frame_choice_ablation
mkdir -p "$out"
if (( $# == 0 )); then set -- replay campus graco campus_paper graco_paper; fi
for dataset in "$@"; do
    case "${dataset%_paper}" in
        replay|campus)
            args=(--datasets acl_jackal acl_jackal2 hathor sparkal1 sparkal2 thoth
                  --pose-max-dt 0.06 --skip-unposed-images)
            if [[ $dataset == replay ]]; then
                args+=(--dataset-root /data/campus_kf_all --n-skip 1 --jist-threshold 0.4
                       --pr-best-match-per-robot --pr-causal)
            else
                args+=(--dataset-root /data/campus --n-skip 5 --jist-threshold 0.8)
            fi ;;
        graco)
            args=(--dataset-root /data/graco --datasets ground-0{1..6}
                  --pose-max-dt 0.02 --n-skip 5 --jist-threshold 0.8) ;;
        *) echo "Expected replay, campus or graco" >&2; exit 1 ;;
    esac
    if [[ $dataset == *_paper ]]; then args+=(--jist-rank-before-exclusion); fi
    for n in 10 15 20 30; do
        stem="$out/${dataset}_$n"
        echo "Exporting $stem.csv"
        build/examples/jist_mixvpr_recall_example "${args[@]}" --n-seq "$n" \
            --positive-distance 5 --positive-yaw-degrees 30 --min-time-separation 30 \
            --gt-sample-period 1 --recall-tolerance 1 --max-sequences 0 \
            --jist-engine onnx_model/trt/JIST_r18_512_seqgem_frames_fp16.engine \
            --jist-refinement-candidates-csv "$stem.csv" > "$stem.log" 2>&1 || {
                tail "$stem.log" >&2; exit 1;
            }
        wc -l "$stem.csv"
    done
done
