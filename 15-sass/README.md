# Uniform registers and uniform predicates in SASS

NVIDIA GPUs have a scalar uniform datapath for values that are identical in
every lane of a warp. In disassembly:

- `URn` names a uniform register and `U...` instructions operate on it.
- `UPn` names a uniform predicate. It carries one warp-wide Boolean value,
  unlike the per-lane predicates `Pn`.

CUDA C++ and PTX do not let source code allocate a particular SASS register.
`ptxas` proves that a value is uniform and chooses the uniform datapath. This
example gives it two natural cases:

1. `blockIdx.x` is CTA-wide, so Hopper lowers it to `S2UR UR10, SR_CTAID.X`.
2. `seed + blockIdx.x` is a uniform 64-bit addition. The low-word `UIADD3`
   writes its carry to `UP1`, and `UIADD3.X` consumes `UP1` for the high word.

Build and run on an SM90/SM90a GPU:

```bash
make 15-sass/uniform_register_predicate
./bin/15-sass/uniform_register_predicate
```

Generate and inspect the cubin without running a GPU kernel:

```bash
./15-sass/inspect.sh
```

With CUDA 12.0 targeting `sm_90a`, the relevant output includes instructions
of this form (register numbers can change between toolkit releases):

```text
S2UR       UR10, SR_CTAID.X
UIADD3     UR4, UP1, UR10, UR4, URZ
UIADD3.X   UR5, URZ, UR5, URZ, UP1, !UPT
```

The uniform register file is a compiler-managed optimization, not shared
storage and not a synchronization primitive. A value is eligible only when it
is identical across all active lanes; thread-dependent values remain in `Rn`
and their conditions remain in `Pn`.
