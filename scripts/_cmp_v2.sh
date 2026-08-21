#!/bin/bash
cd /home/gc/cuda-tutorial
printf '%-26s %12s %12s %12s\n' "config (S Hq Hkv)" "v1(ms)" "v2(ms)" "FlashInfer"
printf '%-26s %12s %12s %12s\n' "--------------------------" "------" "------" "----------"
for cfg in "512 32 8" "1024 32 8" "2048 32 8" "4096 32 8" "2048 32 1" "2048 8 8"; do
    v1=$(./bin/13-attention/gqa_cute_dispatched $cfg 1 | awk '/Average/{print $4}')
    v2=$(./bin/13-attention/gqa_cute_dispatched_v2 $cfg 1 | awk '/Average/{print $4}')
    fi=$(./bin/13-attention/gqa_flashinfer $cfg | awk '/Average/{print $4}')
    v1_v2_ratio=$(awk "BEGIN{printf \"%.2f\", $v2/$v1}")
    v2_fi_ratio=$(awk "BEGIN{printf \"%.2f\", $v2/$fi}")
    printf '%-26s %12s %12s %12s   v2/v1=%s v2/FI=%s\n' "$cfg" "$v1" "$v2" "$fi" "$v1_v2_ratio" "$v2_fi_ratio"
done
