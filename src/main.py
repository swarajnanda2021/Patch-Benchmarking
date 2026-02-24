import argparse
from benchmarking.src.config import load_run_config, get_all_run_names
from benchmarking.src.runner import run_benchmarks


def main():
    parser = argparse.ArgumentParser("DINO Benchmarking")
    parser.add_argument("--run", required=True, help="Run name(s), comma-separated, or 'all'")
    parser.add_argument("--cluster_config", default="cluster.yaml")
    parser.add_argument("--runs_config", default="runs.yaml")
    parser.add_argument("--override", nargs="*", default=[], help="key=value overrides")
    args = parser.parse_args()

    run_names = (
        get_all_run_names(args.runs_config) if args.run == "all"
        else [r.strip() for r in args.run.split(",")]
    )

    for run_name in run_names:
        config = load_run_config(run_name, args.cluster_config, args.runs_config, args.override)
        run_benchmarks(config)


if __name__ == "__main__":
    main()
