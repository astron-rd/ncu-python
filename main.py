#!/usr/bin/env python3

import argparse

from ncu import NCU


def get_argument_parser():
    parser = argparse.ArgumentParser(description="NVIDIA Compute CLI wrapper")
    parser.add_argument(
        "--commandline",
        "-cmd",
        type=str,
        required=True,
        help="Specify the command line",
    )

    parser.add_argument(
        "--kernel", "-k", type=str, required=False, help="Specify the kernel name"
    )

    parser.add_argument(
        "--mock",
        "-m",
        type=str,
        help="Specify mock input file to use instead of profiling output",
    )

    parser.add_argument(
        "--output", "-o", type=str, help="Write full profiling output to file"
    )
    return parser


def print_results(kernel, results):
    print(f">>> {kernel if kernel else 'kernel'}")
    n = max(map(lambda x: len(x), results.keys()))
    for key, value in results.items():
        if isinstance(value, float):
            value = "{:.3f}".format(value)
        key = key.ljust(n, " ")
        print(f"\t{key}: {value}", end="")
        if "runtime" in key:
            print(" ms")
        elif "flops" in key:
            print(" GFLOP/s")
        elif "ops_xu" in key:
            print(" GOP/s")
        elif "ops_tensor" in key:
            print(" TOP/s")
        elif "bandwidth" in key:
            print(" GB/s")
        elif "pct peak" in key:
            print(" %")
        else:
            print()


if __name__ == "__main__":
    parser = get_argument_parser()
    args = parser.parse_args()
    ncu = NCU(args.commandline, args.kernel, args.mock)
    result = ncu.parse()
    print_results(args.kernel, result)
    if args.output:
        open(args.output, "w").write(ncu.get_output())
