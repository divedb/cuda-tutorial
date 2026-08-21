#!/bin/bash
# Profile kernels with Nsight Compute
# Usage: ./scripts/profile_ncu.sh <target> [kernel_name]

TARGET=$1
KERNEL_FILTER=${2:-".*"}
name=$(basename "$TARGET")

if [ -z "$TARGET" ]; then
    echo "Usage: $0 <target_name> [kernel_regex_filter]"
    echo "Example: $0 02-profiling-basics/02-nsight-compute/ncu_demo"
    exit 1
fi

ncu --set full \
    --kernel-name "${KERNEL_FILTER}" \
    --import-source yes \
    -o "build/ncu_${name}" \
    "bin/${TARGET}"
