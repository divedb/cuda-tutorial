# CUDA Tutorial - Top Level Makefile
# Usage:
#   make                - Build all targets (release)
#   make debug          - Build with debug flags
#   make profile        - Build with profiling flags
#   make clean          - Clean all builds
#   make list           - List all targets
#   make <path>         - Build specific target by path
#   make run_<name>     - Build and run by last component name

NVCC          ?= nvcc
NVCC_FLAGS    ?= -O3 -arch=sm_80 -std=c++17
NVCC_DEBUG    ?= -O0 -g -G -arch=sm_80 -std=c++17
NVCC_PROFILE  ?= -O3 -arch=sm_80 -std=c++17 -lineinfo

COMMON_DIR    := common
CUTLASS_DIR   := third_party
BUILD_DIR     := build
BIN_DIR       := bin

COMMON_DEPS   := $(COMMON_DIR)/helpers.h $(COMMON_DIR)/timing.h

CU_FILES      := $(patsubst ./%,%,$(shell find . -name '*.cu' \
	-not -path './third_party/*' -not -path './14-gqa/attention-puzzles/*'))
EXE_NAMES     := $(notdir $(basename $(CU_FILES)))
EXE_PATHS     := $(basename $(CU_FILES))
# Name-only shortcuts are only safe for sources in subdirectories.
# Root-level files (e.g., layout.cu, main.cu) already have direct path targets,
# and creating duplicate name rules for them can cause recursive make calls.
SUBDIR_CU_FILES := $(foreach f,$(CU_FILES),$(if $(findstring /,$(f)),$(f)))
SHORTCUT_NAMES  := $(notdir $(basename $(SUBDIR_CU_FILES)))

# Map binary name -> source file path
define name_to_path
$(shell grep -l '^$(1)$$' $(patsubst %.cu,%,$(CU_FILES)) 2>/dev/null || echo "")
endef

.PHONY: all debug profile clean list dirs help $(SHORTCUT_NAMES) 14-gqa gpa_v1

all: dirs $(EXE_PATHS)

debug: NVCC_FLAGS = $(NVCC_DEBUG)
debug: all

profile: NVCC_FLAGS = $(NVCC_PROFILE)
profile: all

dirs:
	mkdir -p $(BUILD_DIR) $(BIN_DIR)

# Build the GQA tutorial chapter as a group. Keep the commonly mistyped
# `gpa_v1` command as a compatibility alias for the correctly named target.
GQA_EXAMPLES := $(basename $(wildcard 14-gqa/*.cu))
14-gqa: $(GQA_EXAMPLES)
gpa_v1: gqa_v1

# The asynchronous-copy puzzle requires Ampere or newer PTX instructions.
14-gqa/gqa_v7_cp_async: NVCC_FLAGS = -O3 -arch=sm_80 -std=c++17

CUTLASS_INCLUDES := -I$(CUTLASS_DIR)/include -I$(CUTLASS_DIR)/tools/util/include

# FlashInfer C++ is header-only and uses its vendored CUTLASS headers.
FLASHINFER_DIR := third_party/flashinfer
FLASHINFER_EXAMPLES := 13-attention/gqa_flashinfer \
	13-attention/gqa_kv_cache_flashinfer
$(FLASHINFER_EXAMPLES): NVCC_FLAGS = -O3 -arch=sm_89 -std=c++17
$(FLASHINFER_EXAMPLES): CUTLASS_INCLUDES += -I$(FLASHINFER_DIR)/include \
	-I$(FLASHINFER_DIR)/3rdparty/cutlass/include \
	-I$(FLASHINFER_DIR)/3rdparty/cutlass/tools/util/include

# CuTe headers from the CUTLASS checkout nested under third_party/cutlass.
13-attention/gqa_cute: CUTLASS_INCLUDES += -Ithird_party/cutlass/include \
	-Ithird_party/cutlass/tools/util/include

# v2 uses SM80 tensor-core mma atoms; build for the Ada target directly.
13-attention/gqa_cute_v2: NVCC_FLAGS = -O3 -arch=sm_89 -std=c++17
13-attention/gqa_cute_v2: CUTLASS_INCLUDES += -Ithird_party/cutlass/include \
	-Ithird_party/cutlass/tools/util/include

# gqa_cute_dispatched reuses the SM80 CuTe kernel from gqa_cute_v2 but wraps
# it in a SinglePrefillWithKVCacheDispatched API compatible with FlashInfer,
# so it needs both the CuTe headers and FlashInfer's params/variant headers.
13-attention/gqa_cute_dispatched: NVCC_FLAGS = -O3 -arch=sm_89 -std=c++17
13-attention/gqa_cute_dispatched: CUTLASS_INCLUDES += -Ithird_party/cutlass/include \
	-Ithird_party/cutlass/tools/util/include \
	-Ithird_party/flashinfer/include \
	-Ithird_party/flashinfer/3rdparty/cutlass/include \
	-Ithird_party/flashinfer/3rdparty/cutlass/tools/util/include

# gqa_cute_dispatched_v2 uses cp.async + double-buffered pipelining; same
# include paths as v1.
13-attention/gqa_cute_dispatched_v2: NVCC_FLAGS = -O3 -arch=sm_89 -std=c++17
13-attention/gqa_cute_dispatched_v2: CUTLASS_INCLUDES += -Ithird_party/cutlass/include \
	-Ithird_party/cutlass/tools/util/include \
	-Ithird_party/flashinfer/include \
	-Ithird_party/flashinfer/3rdparty/cutlass/include \
	-Ithird_party/flashinfer/3rdparty/cutlass/tools/util/include

# Iterative single-prefill variants share v2's Ada/CuTe configuration.
13-attention/gqa_cute_dispatched_v%: NVCC_FLAGS = -O3 -arch=sm_89 -std=c++17
13-attention/gqa_cute_dispatched_v%: CUTLASS_INCLUDES += -Ithird_party/cutlass/include \
	-Ithird_party/cutlass/tools/util/include \
	-Ithird_party/flashinfer/include \
	-Ithird_party/flashinfer/3rdparty/cutlass/include \
	-Ithird_party/flashinfer/3rdparty/cutlass/tools/util/include

# Per-target architecture override for Hopper WGMMA tutorial.
HOPPER_WGMMA_SRC := 06-tensorcore/hopper_wgmma_gemm
$(HOPPER_WGMMA_SRC): NVCC_FLAGS = -O3 -arch=sm_90a -std=c++17

# Every source in 10-hopper demonstrates an SM90/SM90a-only facility.  Keep
# the project-wide default at sm_80, but compile this chapter for Hopper.
HOPPER_DEMOS := $(basename $(wildcard 10-hopper/*/*.cu))
$(HOPPER_DEMOS): NVCC_FLAGS = -O3 -arch=sm_90a -std=c++17 -lineinfo
10-hopper/03-tma-copy/tma_copy: LDLIBS += -lcuda

# Uniform registers/predicates are most clearly exposed by Hopper SASS.
15-sass/uniform_register_predicate: NVCC_FLAGS = -O3 -arch=sm_90a -std=c++17 -lineinfo

# Per-target library dependency for the cuBLAS exercise.
07-exercise/gemm_cublas: LDLIBS += -lcublas

# v16 targets the Ada architecture of the development GPU so ptxas allocates
# registers for the part the numbers were measured on.
07-exercise/gemm_v16_warptile: NVCC_FLAGS = -O3 -arch=sm_89 -std=c++17

# v17 additionally needs a tensor-core-capable architecture for wmma TF32.
07-exercise/gemm_v17_tf32_tensorcore: LDLIBS += -lcublas
07-exercise/gemm_v17_tf32_tensorcore: NVCC_FLAGS = -O3 -arch=sm_89 -std=c++17

# gemm_best reuses the tensor-core benchmarking harness and links cuBLAS.
07-exercise/gemm_best: LDLIBS += -lcublas
07-exercise/gemm_best: NVCC_FLAGS = -O3 -arch=sm_89 -std=c++17

# Temporary best GEMM sandbox target.
12-tmp/gemm_best: LDLIBS += -lcublas
12-tmp/gemm_best: NVCC_FLAGS = -O3 -arch=sm_89 -std=c++17

# Build by source path (e.g., make 01-introduction/00-hello-world/hello_world)
$(EXE_PATHS): %: %.cu $(COMMON_DEPS) dirs
	@mkdir -p $(BIN_DIR)/$(dir $@)
	$(NVCC) $(NVCC_FLAGS) -I$(COMMON_DIR) $(CUTLASS_INCLUDES) -o $(BIN_DIR)/$@ $< $(LDLIBS)

# Run by source path
run_%:
	@name=$$(echo $* | tr '/' '_'); \
	path="$*"; \
	if [ -f "bin/$$path" ]; then \
		./bin/$$path; \
	elif [ -f "bin/$$(echo $* | sed 's|_|/|g')" ]; then \
		./bin/$$(echo $* | sed 's|_|/|g'); \
	elif [ -f "$$path.cu" ]; then \
		$(MAKE) "$$path" && ./bin/$$path; \
	else \
		echo "Target not found. Use 'make list' to see available targets."; \
		false; \
	fi

run_hopper_wgmma:
	$(MAKE) $(HOPPER_WGMMA_SRC) && ./$(BIN_DIR)/$(HOPPER_WGMMA_SRC)

# Shortcut: build by name only
$(SHORTCUT_NAMES):
	@found=0; \
	for f in $(SUBDIR_CU_FILES); do \
		src=$${f#./}; \
		exe=$${src%.cu}; \
		if [ "$$(basename $$exe)" = "$@" ]; then \
			$(MAKE) "$$exe" && exit 0; \
			found=1; \
		fi; \
	done; \
	if [ $$found -eq 0 ]; then \
		echo "Multiple matches or not found. Use 'make list'."; \
		false; \
	fi

# Profile shortcuts
profile_nsys_%:
	$(MAKE) profile
	@name=$$(echo $* | sed 's/_/\//g'); \
	nsys profile --stats=true -o $(BUILD_DIR)/nsys_$* bin/$$name

profile_ncu_%:
	$(MAKE) profile
	@name=$$(echo $* | sed 's/_/\//g'); \
	ncu --set full -o $(BUILD_DIR)/ncu_$* bin/$$name

list:
	@echo "Available targets:"
	@for f in $(CU_FILES); do \
		src=$${f#./}; \
		exe=$${src%.cu}; \
		name=$$(basename $$exe); \
		printf "  %-40s - make %s\n" "$$exe" "$$name"; \
	done

clean:
	rm -rf $(BUILD_DIR) $(BIN_DIR)

help:
	@echo "CUDA Tutorial Makefile"
	@echo "  make                    - Build all targets (release)"
	@echo "  make debug              - Build with debug symbols and -G"
	@echo "  make profile            - Build with lineinfo for profiling"
	@echo "  make <path>             - Build by path (e.g., 01-introduction/00-hello-world/hello_world)"
	@echo "  make <name>             - Build by name (e.g., hello_world)"
	@echo "  make list               - List all targets"
	@echo "  make clean              - Clean all"
	@echo "  make profile_nsys_<target> - Profile with Nsight Systems"
	@echo "  make profile_ncu_<target>  - Profile with Nsight Compute"
