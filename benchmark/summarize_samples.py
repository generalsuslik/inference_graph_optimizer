"""Joint bootstrap intervals for pass classes and ablation interactions.

Usage: python benchmark/summarize_samples.py benchmark/results/paper-run/*.metadata.json
Prints CSV to stdout. Requires the paired samples saved alongside each metadata file.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

from ablation import PASSES, bootstrap_medians, interval


def summarize(path):
    metadata = json.loads(path.read_text())
    samples_path = path.with_name(path.name.removesuffix(".metadata.json") + ".samples.npz")
    with np.load(samples_path) as saved:
        samples = saved["samples_ms"]
        timed = saved["timed_config_indices"].tolist()
    configurations = metadata["configurations"]
    row_of = {config: row for row, config in enumerate(timed)}
    by_label = {config["label"]: i for i, config in enumerate(configurations)}
    medians = np.median(samples, axis=1)
    boot = bootstrap_medians(samples, metadata["bootstrap_resamples"], metadata["seed"])

    def row(label):
        index = by_label[label]
        if configurations[index]["invalid"]:
            return None
        alias = configurations[index]["same_as"]
        return row_of[index if alias is None else alias]

    def difference(before, after):
        a, b = row(before), row(after)
        if a is None or b is None:
            return None
        return medians[a] - medians[b], boot[a] - boot[b]

    base = row("original")
    full = f"+{PASSES[-1]}"
    metrics = {}
    for label, before, after in (("full_vs_original", "original", full),
                                  ("full_vs_round_trip", "round trip", full)):
        metrics[label] = difference(before, after)
    classes = {"computation_removing": ["fold-constants"],
               "operator_removing": ["fold-conv-bn", "fuse-conv-relu", "fuse-layer-norm", "fuse-gelu"],
               "enabling_first_step_including_dce": ["eliminate-identity"]}
    steps = {}
    previous = "round trip"
    for p in PASSES:
        steps[p] = difference(previous, f"+{p}")
        previous = f"+{p}"
        loo = difference(f"-{p}", full)
        if loo is not None and steps[p] is not None:
            metrics[f"interaction:{p}"] = (loo[0] - steps[p][0], loo[1] - steps[p][1])
        else:
            metrics[f"interaction:{p}"] = None
    for name, passes in classes.items():
        metrics[name] = (sum(steps[p][0] for p in passes), sum(steps[p][1] for p in passes)) \
            if all(steps[p] is not None for p in passes) else None
    for metric, value in metrics.items():
        if value is None:
            point, lo, hi = np.nan, np.nan, np.nan
        else:
            point = value[0] / medians[base] * 100
            lo, hi = interval(value[1] / boot[base] * 100)
        yield {"model": metadata["model"], "threads": metadata["threads"],
               "metric": metric, "pct_original": point, "lo": lo, "hi": hi}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path, nargs="+")
    args = parser.parse_args()
    writer = csv.DictWriter(sys.stdout, fieldnames=["model", "threads", "metric", "pct_original", "lo", "hi"])
    writer.writeheader()
    for path in args.metadata:
        writer.writerows(summarize(path))


if __name__ == "__main__":
    main()
