#!/usr/bin/env python3
"""Benchmark grouped-query attention through FlashInfer's Python API."""

import argparse
import math
import time
import sys

try:
    import torch
except ImportError as error:
    raise SystemExit("A CUDA build of PyTorch is required") from error

try:
    import flashinfer
except ImportError as error:
    raise SystemExit("Install a dependency-matched flashinfer-python package") from error


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", type=int, default=1024)
    parser.add_argument("--query-heads", type=int, default=32)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--backend", choices=("auto", "fa2", "fa3"), default="fa2")
    parser.add_argument("--non-causal", action="store_true")
    args = parser.parse_args()
    for name in ("sequence", "query_heads", "kv_heads", "head_dim", "iterations"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.warmup < 0:
        parser.error("--warmup must be non-negative")
    if args.query_heads % args.kv_heads:
        parser.error("--query-heads must be divisible by --kv-heads")
    return args


def reference_gqa(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool
) -> torch.Tensor:
    """Explicit FP32 reference; K/V expansion is only for validation."""
    sequence, query_heads, head_dim = q.shape
    group_size = query_heads // k.shape[1]
    expanded_k = k.repeat_interleave(group_size, dim=1).float()
    expanded_v = v.repeat_interleave(group_size, dim=1).float()
    scores = torch.matmul(
        q.float().permute(1, 0, 2), expanded_k.permute(1, 2, 0)
    ) / math.sqrt(head_dim)
    if causal:
        mask = torch.ones(
            sequence, sequence, dtype=torch.bool, device=q.device
        ).triu_(diagonal=1)
        scores.masked_fill_(mask, float("-inf"))
    probabilities = torch.softmax(scores, dim=-1)
    return torch.matmul(
        probabilities, expanded_v.permute(1, 0, 2)
    ).permute(1, 0, 2)


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        print("A CUDA GPU is required", file=sys.stderr)
        return 1

    torch.manual_seed(1234)
    causal = not args.non_causal
    shape_q = (args.sequence, args.query_heads, args.head_dim)
    shape_kv = (args.sequence, args.kv_heads, args.head_dim)
    q = torch.randn(shape_q, device="cuda", dtype=torch.float16)
    k = torch.randn(shape_kv, device="cuda", dtype=torch.float16)
    v = torch.randn(shape_kv, device="cuda", dtype=torch.float16)

    def attention() -> torch.Tensor:
        return flashinfer.single_prefill_with_kv_cache(
            q,
            k,
            v,
            causal=causal,
            kv_layout="NHD",
            use_fp16_qk_reduction=False,
            backend=args.backend,
        )

    # The first call can JIT-compile a shape/dtype/backend specialization.
    output = attention()
    for _ in range(args.warmup):
        output = attention()
    torch.cuda.synchronize()

    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    host_start = time.perf_counter()
    start_event.record()
    for _ in range(args.iterations):
        output = attention()
    end_event.record()
    end_event.synchronize()
    host_end = time.perf_counter()

    kernel_ms = start_event.elapsed_time(end_event) / args.iterations
    end_to_end_ms = (host_end - host_start) * 1000.0 / args.iterations
    reference = reference_gqa(q, k, v, causal)
    difference = (output.float() - reference).abs()
    max_abs = difference.max().item()
    cosine = torch.nn.functional.cosine_similarity(
        output.float().flatten(), reference.flatten(), dim=0
    ).item()
    passed = torch.allclose(output.float(), reference, rtol=2e-2, atol=2e-2)

    print("=== FlashInfer Python GQA ===")
    print(
        f"S={args.sequence} Hq={args.query_heads} Hkv={args.kv_heads} "
        f"D={args.head_dim} causal={causal} FP16 group_size="
        f"{args.query_heads // args.kv_heads} backend={args.backend}"
    )
    print(f"FlashInfer version: {getattr(flashinfer, '__version__', 'unknown')}")
    print(f"CUDA event time:  {kernel_ms:.3f} ms/call")
    print(f"Host-to-host time: {end_to_end_ms:.3f} ms/call")
    print(
        f"Validation: {'PASS' if passed else 'FAIL'} "
        f"(max abs {max_abs:.3e}, cosine {cosine:.8f})"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
