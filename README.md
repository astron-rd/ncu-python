# ncu-python

A small Python wrapper around NVIDIA Nsight Compute (`ncu`) that profiles a
kernel and prints a compact summary of its key metrics: runtime, achieved
FLOPs per precision, memory bandwidth, pipeline utilization, and percentage
of peak DRAM throughput.

## What it does

Given a command line that launches a CUDA program, `ncu-python`:

1. Runs `ncu --query-metrics` to pick the right metric names for the current
   GPU. DRAM byte counters are named differently across architectures.
   Ada and older use `dram__bytes_*`, Blackwell uses `fbpa__dram_*`. If
   neither is exposed, bandwidth is reported as `n/a` and only the
   percentage-of-peak figure is used.
2. Profiles the program with a fixed set of metrics, either for one named
   kernel (`-k`) or for every kernel `ncu` encounters (auto-detected).
3. Parses the `ncu` output and prints a summary per kernel:
   - launch configuration (grid, block)
   - runtime (ms)
   - achieved FLOPs/s for half, single, and double precision (GFLOP/s)
   - XU pipe ops/s (GOP/s)
   - read / write / total memory bandwidth (GB/s, plus % of peak when
     available)
   - pipeline instruction-executed and cycles-active utilization (%), and
     DRAM percentage of peak, for all pipes that report non-zero values

Zero-valued metrics and pipes are filtered out to keep the output short.

## Requirements

- NVIDIA Nsight Compute (`ncu`) in `PATH`, with profiling permissions
  (see NVIDIA's docs on `--clock-control none` and counter access)
- Python 3 (no third-party packages)

## Usage

```
python3 main.py [options] <command> [command args...]
```

Profile every kernel in a program:

```
python3 main.py ./my_program --flag value
```

Profile a single kernel:

```
python3 main.py -k my_kernel ./my_program
```

Options:

| Flag | Meaning |
|------|---------|
| `-k`, `--kernel NAME` | Profile only this kernel (name may contain `_`) |
| `-m`, `--mock FILE` | Parse `ncu` output from FILE instead of profiling |
| `-o`, `--output FILE` | Write the full `ncu` output to FILE |
| `-q`, `--quiet` | Do not print the program's own output |

The `--mock` flag is useful for parsing stored `ncu` output (e.g. captured
with `ncu -o report.ncu-rep --export` and converted to text) without
re-running the program.

## Example output

```
>>> my_kernel
	configuration           : grid=(1024, 1, 1), block=(256, 1, 1)
	runtime                 : 0.512 ms
	flops_sp                : 1234.567 GFLOP/s
	bandwidth_read          : 812.345 GB/s
	bandwidth_write         : 406.172 GB/s
	bandwidth_total         : 1218.517 GB/s (85.2% of peak)
	pct peak dram_throughput: 85.2 %
	inst executed alu       : 45.23 %
	cycles active lsu       : 62.11 %
```

(Metrics with a value of zero are omitted. The table shows a kernel with
single-precision FLOPs only.)

## Layout

- `main.py` is the CLI entry point and handles result formatting.
- `ncu.py` holds the `NCU` class: metric selection, profiling, and output parsing.