# Grouped-query attention

## CuTe implementation

`gqa_cute.cu` uses the CuTe tensor and layout abstractions vendored in
`third_party/cutlass` for BHSD global-memory views and tiled shared-memory K/V
views. It implements causal or non-causal FP32 GQA with online softmax and does
not allocate an attention-score matrix.

```bash
make 13-attention/gqa_cute
./bin/13-attention/gqa_cute
./bin/13-attention/gqa_cute 1 8 2 256 64 1
```

This is a CUDA-core teaching implementation. It demonstrates CuTe composition
and tiled memory movement, but it does not yet use CuTe MMA atoms or tensor
cores.

`grouped_query_attention.cu` implements the GQA forward pass in raw CUDA. It
uses no attention library and does not materialize the quadratic attention
matrix. A block computes one output row using a cooperative dot-product
reduction and numerically stable online softmax.

Build and run the default causal example:

```bash
make 13-attention/grouped_query_attention
./bin/13-attention/grouped_query_attention
```

Or choose `batch`, query heads, K/V heads, sequence length, head dimension,
and causal mode:

```bash
./bin/13-attention/grouped_query_attention 2 8 2 128 64 1
```

The number of query heads must be divisible by the number of K/V heads. GQA
maps each consecutive group of `query_heads / kv_heads` query heads to one K/V
head. Setting both head counts equal gives multi-head attention; setting the
K/V head count to one gives multi-query attention. This example supports head
dimensions up to 256.

This is an instructional FP32 kernel. Production kernels normally tile several
rows, vectorize memory operations, and use tensor cores (often FP16/BF16) for
substantially higher throughput.

## FlashInfer implementation

### C++ interface

`gqa_flashinfer.cu` calls the vendored FlashInfer header-only C++ interface
directly. It specializes the causal FP16 prefill kernel for head dimension 128,
uses native grouped heads, benchmarks it, and checks sampled output rows against
an FP32 host reference.

```bash
make 13-attention/gqa_flashinfer
./bin/13-attention/gqa_flashinfer
./bin/13-attention/gqa_flashinfer 2048 32 8
```

The three optional arguments are sequence length, query-head count, and K/V-head
count. The latter must divide the query-head count.

`gqa_kv_cache_flashinfer.cu` shows the complete single-request lifecycle: write
prompt K/V into an application-owned contiguous cache, run causal prefill,
append one new token's K/V, and decode against the extended cache. Both
attention calls fuse Llama RoPE.

```bash
make 13-attention/gqa_kv_cache_flashinfer
./bin/13-attention/gqa_kv_cache_flashinfer
```

### Python interface

`gqa_flashinfer.py` runs the optimized FlashInfer single-request prefill kernel
with NHD tensors through the installed `flashinfer-python` package. FlashInfer
accepts different query-head and K/V-head counts, so K and V are not repeated
in memory. The Python package should be installed with its matching dependencies;
the vendored checkout remains the source for the direct C++ example above.

Install a CUDA build of PyTorch and FlashInfer following the
[official installation guide](https://docs.flashinfer.ai/installation.html).
For current FlashInfer releases, the basic packages are:

```bash
python3 -m pip install flashinfer-python flashinfer-cubin
```

Run and validate against a straightforward PyTorch FP32 reference:

```bash
python3 13-attention/gqa_flashinfer.py
python3 13-attention/gqa_flashinfer.py \
  --sequence 2048 --query-heads 32 --kv-heads 8 --head-dim 128
```

Pass `--non-causal` for bidirectional attention. The first call can trigger
FlashInfer JIT compilation and is excluded from the benchmark timing. The
default `--backend fa2` matches the C++ example; `auto` allows FlashInfer to
select another backend where supported.

Profile one warmed-up FlashInfer attention launch with Nsight Compute:

```bash
ncu --profile-from-start off --set basic --target-processes all \
  python3 13-attention/gqa_flashinfer.py --profile-one
```
