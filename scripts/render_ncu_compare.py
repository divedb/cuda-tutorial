#!/usr/bin/env python3
"""Aggregate NCU per-run CSVs and print a side-by-side comparison table.

Inputs : build/ncu_compare/<config>__<backend>.csv  (raw NCU --csv output)
Outputs:
   build/ncu_compare/summary.csv   (long-format: config,backend,metric,value)
   stdout                          (pretty side-by-side table)

NCU's CSV wraps a mangled kernel name in the 5th column that itself contains
commas (e.g. SinglePrefillWithKVCacheKernel<..., __half, __half, ...>), so a
plain awk -F',' split is unsafe. We use the stdlib csv module instead.
"""
import csv
import glob
import os
import sys

OUT_DIR = os.environ.get("OUT_DIR", "build/ncu_compare")
SUMMARY_CSV = os.path.join(OUT_DIR, "summary.csv")

# (ncu metric name, display label, divisor applied to the raw value).
# Divisors convert raw NCU units to the display unit: ns -> ms (1e6),
# bytes -> MiB (2^20), and 1 otherwise.
METRIC_DISPLAY = [
    ("gpu__time_duration.sum",
     "Duration (ms)", 1_000_000),
    ("sm__warps_active.avg.pct_of_peak_sustained_active",
     "Occupancy (%)", 1),
    ("sm__throughput.avg.pct_of_peak_sustained_elapsed",
     "SM throughput (%)", 1),
    ("dram__throughput.avg.pct_of_peak_sustained_elapsed",
     "DRAM throughput (%)", 1),
    ("dram__bytes.sum",
     "DRAM bytes (MiB)", 1 << 20),
    ("sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_elapsed",
     "Tensor core (%)", 1),
    ("smsp__inst_executed_pipe_tensor_op_hmma.sum",
     "HMMA insts", 1),
    ("smsp__inst_executed_pipe_lsu.sum",
     "LSU insts", 1),
    ("sm__inst_executed_op_ldsm.sum",
     "ldmatrix insts", 1),
    ("lts__t_sector_hit_rate.pct",
     "L2 hit rate (%)", 1),
    ("l1tex__t_sector_hit_rate.pct",
     "L1 hit rate (%)", 1),
]


def parse_per_run_csv(path):
    """Yield (metric_name, value) pairs from one raw NCU --csv file."""
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            yield row["Metric Name"], row["Metric Value"]


def parse_filename(path):
    """'<config>__<backend>.csv' -> (config, backend)."""
    base = os.path.basename(path)
    stem = base[:-len(".csv")] if base.endswith(".csv") else base
    if "__" not in stem:
        return None, None
    cfg, backend = stem.rsplit("__", 1)
    return cfg, backend


def main():
    # config -> backend -> {metric_name: raw_value}
    data = {}
    config_order = []
    backend_order = []

    # Write long-format summary.csv while collecting in-memory.
    with open(SUMMARY_CSV, "w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["config", "backend", "metric", "value"])
        for path in sorted(glob.glob(os.path.join(OUT_DIR, "*__*.csv"))):
            cfg, backend = parse_filename(path)
            if cfg is None:
                continue
            if cfg not in data:
                data[cfg] = {}
                config_order.append(cfg)
            if backend not in backend_order:
                backend_order.append(backend)
            data[cfg][backend] = {}
            for metric_name, value in parse_per_run_csv(path):
                data[cfg][backend][metric_name] = value
                writer.writerow([cfg, backend, metric_name, value])

    # Default backend display order: FlashInfer first, CuTe second.
    backend_order = sorted(
        backend_order,
        key=lambda b: {"flashinfer": 0, "cute": 1}.get(b, 2),
    )

    # Pretty-printed per-config table.
    print("=" * 72)
    print(" CuTe vs FlashInfer SinglePrefillWithKVCacheDispatched (NCU)")
    print("=" * 72)
    print(f" Raw CSV : {SUMMARY_CSV}")
    print(f" Reports : {OUT_DIR}/baseline_{{flashinfer,cute}}.ncu-rep")
    print("=" * 72)
    print()

    col_w = 14
    for cfg in config_order:
        print(f"---- {cfg} ----")
        header = f"  {'Metric':<26}"
        for be in backend_order:
            header += f" {be:>{col_w}}"
        header += f" {'ratio CuTe/FI':>{col_w}}"
        print(header)

        for metric_name, label, div in METRIC_DISPLAY:
            row = f"  {label:<26}"
            fi_val = None
            cu_val = None
            for be in backend_order:
                raw = data.get(cfg, {}).get(be, {}).get(metric_name)
                if raw is None or raw == "":
                    row += f" {'-':>{col_w}}"
                    continue
                try:
                    scaled = float(raw) / div
                except ValueError:
                    row += f" {'-':>{col_w}}"
                    continue
                row += f" {scaled:>{col_w}.3f}"
                if be == "flashinfer":
                    fi_val = scaled
                elif be == "cute":
                    cu_val = scaled
            if fi_val is not None and cu_val is not None and fi_val != 0:
                row += f" {cu_val / fi_val:>{col_w - 1}.2f}x"
            else:
                row += f" {'-':>{col_w}}"
            print(row)
        print()


if __name__ == "__main__":
    main()
