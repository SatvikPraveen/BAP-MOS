"""Build the result tables in results/ from the test exports in inference_output/.

    python scripts/make_tables.py prostate
    python scripts/make_tables.py bladder

Runs that are not there are skipped, so this also works with only some of the methods."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bapmos.results.collate_seeds import build_corpus, ingest_inference_run, ingest_summary

SEEDS = ["seed42", "seed43_rep2", "seed44_rep3"]
# fixed ratios and policies: the folder name is already the run name
SCHEDULES = [
    "box_point",
    "boxpoint_box_point",
    "ucb1_global",
    "ucb1_per_organ",
    "epsilon_greedy_per_organ",
    "epsilon_decay_per_organ",
]
BAPMOS = ["bapmos", "bapmos_medsam", "bapmos_random", "bapmos_heuristic", "bapmos_greedy"]
BASELINES = ["unet", "medsam", "nnunet"]


def folders(parent, pattern="*"):
    """Sorted subfolders, without hidden ones."""
    return sorted(p for p in parent.glob(pattern) if p.is_dir() and not p.name.startswith("."))


def run_name(folder, dataset):
    """unet_pooled_seed42 -> pooled_seed42, or None if the name does not end in one of our seeds."""
    for seed in SEEDS:
        if folder.name.endswith(f"_{seed}"):
            return f"{dataset}_{seed}"
    return None


def add_prostate_run(method, name, folder):
    """Write results/prostate/pooled/by_seed/<method>/<name>.csv from one export."""
    if not folder.is_dir():
        print(f"skipping {folder.relative_to(ROOT)}: no export")
        return
    print(f"{method} {name}")
    ingest_inference_run(folder.relative_to(ROOT), corpus="prostate", method=method, run_name=name, repo=ROOT)


def add_prostate_schedules():
    exports = ROOT / "inference_output/prostate/pooled"
    for seed in SEEDS:
        for method in ["box", "point"]:
            add_prostate_run(method, f"pooled_{seed}", exports / method / f"{method}_pooled_{seed}")
    for method in SCHEDULES:
        for folder in folders(exports / method):
            add_prostate_run(method, folder.name, folder)


def add_prostate_main():
    exports = ROOT / "inference_output/prostate/pooled"
    # seed 42 may also be exported straight into the method folder
    for method in ["bapmos", "bapmos_medsam"] + BASELINES:
        if (exports / method / "simulation").is_dir() or (exports / method / "case1").is_dir():
            add_prostate_run(method, "pooled_seed42", exports / method)

    for method in BAPMOS:
        for folder in folders(exports / method, "pooled_seed*"):
            add_prostate_run(method, folder.name, folder)
    for method in BASELINES:
        for folder in folders(exports / method):
            if folder.name in ["simulation", "case1", "case2", "metrics", "predictions", "visualizations"]:
                continue
            add_prostate_run(method, run_name(folder, "pooled") or folder.name, folder)


def add_bladder():
    """PFUS1 has no test sites, so each run has a single summary file."""
    for method in folders(ROOT / "inference_output/bladder/pfus1"):
        for folder in folders(method):
            name = run_name(folder, "pfus1")
            if name is None:
                continue
            summary = folder / "metrics/summary_metrics.csv"
            if not summary.is_file():
                print(f"skipping {folder.relative_to(ROOT)}: no metrics")
                continue
            print(f"{method.name} {name}")
            ingest_summary(summary.relative_to(ROOT), corpus="bladder", method=method.name, run_name=name, site="pfus1", repo=ROOT)


parser = argparse.ArgumentParser(description="Build the result tables from the test exports.")
parser.add_argument("corpus", choices=["prostate", "bladder"])
parser.add_argument("--only", choices=["main", "schedules"], help="prostate: only BAP-MOS and the baselines (main), or only box, point, fixed ratios and policies (schedules)")
parser.add_argument("--build-only", action="store_true", help="do not read the exports again, only rebuild the mean and std tables")


if __name__ == "__main__":
    args = parser.parse_args()
    if args.only and args.corpus == "bladder":
        parser.error("--only is for prostate")

    if not args.build_only:
        if args.corpus == "bladder":
            add_bladder()
        else:
            if args.only != "main":
                add_prostate_schedules()
            if args.only != "schedules":
                add_prostate_main()

    for path in build_corpus(args.corpus, repo=ROOT):
        print(f"wrote {path.relative_to(ROOT)}")
