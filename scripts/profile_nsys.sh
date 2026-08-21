#!/bin/bash
# Profile all examples with Nsight Systems
# Usage: ./scripts/profile_nsys.sh [target_name]
# If no target specified, profiles key examples

TARGET=${1:-"all"}
EXAMPLES=(
    "01-introduction/01-vector-add/vector_add"
    "02-profiling-basics/01-nsight-systems/nsys_demo"
    "02-profiling-basics/03-bottleneck-analysis/bottleneck"
    "04-optimization-techniques/03-streams/stream_demo"
    "03-memory-hierarchy/03-coalesced-access/coalesced_vs_strided"
)

if [ "$TARGET" = "all" ]; then
    for exe in "${EXAMPLES[@]}"; do
        name=$(basename "$exe")
        echo "=== Profiling $name with Nsight Systems ==="
        nsys profile --stats=true -o "build/nsys_${name}" "bin/${exe}"
    done
else
    name=$(basename "$TARGET")
    nsys profile --stats=true -o "build/nsys_${name}" "bin/${TARGET}"
fi
