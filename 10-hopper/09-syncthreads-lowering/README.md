# How `__syncthreads()` is lowered

`__syncthreads()` is translated to a traditional CTA barrier, not to a
shared-memory `mbarrier` object.

For this kernel, CUDA 12.0 targeting `sm_90a` emits:

```text
PTX:  bar.sync 0;
SASS: BAR.SYNC 0x0
```

The exact SASS spelling can vary with toolkit version, but the semantic result
is a hardware `BAR` operation. There is no `mbarrier.init`, `mbarrier.arrive`,
or `mbarrier.try_wait` because `__syncthreads()` does not create a 64-bit
shared-memory barrier object or track asynchronous transaction bytes.

## Example

`syncthreads_lowering.cu` has 128 threads publish values to shared memory,
execute `__syncthreads()`, and read a neighbor's value. Build and run it with:

```bash
make 10-hopper/09-syncthreads-lowering/syncthreads_lowering
./bin/10-hopper/09-syncthreads-lowering/syncthreads_lowering
```

Expected output:

```text
__syncthreads correctness: PASSED
```

Run the included static inspection independently of GPU availability:

```bash
./10-hopper/09-syncthreads-lowering/inspect.sh
```

The script compiles PTX and a Hopper cubin into a temporary directory, prints
all `bar`/`mbarrier` synchronization instructions, and then removes the files.

## Why the distinction matters

`__syncthreads()` is an arrive-and-wait rendezvous for every non-exited thread
in a CTA. Its ordinary lowering is equivalent in purpose to `bar.sync 0`.

An `mbarrier` must instead be declared in shared memory and explicitly
initialized. Code then uses separate arrive and wait instructions, optionally
registering transaction bytes completed by TMA. The compiler cannot silently
replace `__syncthreads()` with that protocol because the object lifetime,
participant count, phase handling, and transaction contract are different.
