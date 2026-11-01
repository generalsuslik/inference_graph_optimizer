"""How much each onnx-opt pass contributes to the speedup.

For every model it times, with ORT's own graph optimizations off so only onnx-opt's rewrites count:
  - the original, and an onnx-opt round trip that runs no passes (the control);
  - the passes added one at a time in pipeline order ("+pass");
  - the full pipeline with one pass left out ("-pass");
and, for reference, the original under ORT EXTENDED and ALL. Configurations that produce the same
file are timed once.

Every round runs each configuration once, in a shuffled order, so drift hits them alike (with
several threads, a block of runs instead: see sample_ms). Speedups
and step contributions get 95% bootstrap intervals over the rounds. For steady numbers run it on
one pinned core, and give threaded runs their own cores:
  taskset -c 3 python3 ablation.py --threads 1
  taskset -c 0-3 python3 ablation.py --threads 4
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

from bench import DISABLE_ALL, ENABLE_ALL, EXTENDED, ONNX_DIR, example_feed, node_count, run, session

ROOT = Path(__file__).parent.parent
ONNX_OPT = ROOT / "target" / "release" / "onnx-opt"
RESULTS_DIR = Path(__file__).parent / "results"

# Pipeline::standard's order. dce runs in every configuration: it only removes what the others leave.
PASSES = ["eliminate-identity", "fold-constants", "fold-conv-bn", "fuse-conv-relu", "fuse-layer-norm", "fuse-gelu"]
# Configurations onnx-opt wrote, as opposed to the original file.
VARIANTS = ("control", "cumulative", "leave-one-out")


def optimize(src, dst, passes):
    """Runs onnx-opt with exactly `passes` and returns how many rewrites each one made."""
    out = subprocess.run(
        [ONNX_OPT, src, "-o", dst, "--passes", ",".join(passes)], check=True, capture_output=True, text=True
    ).stdout
    return {name: int(count) for name, count in re.findall(r"^  (\S+)\s+(\d+)$", out, re.M)}


def configs(name, workdir):
    """(label, kind, path, ORT level, rewrites) for every configuration of `name`."""
    original = ONNX_DIR / f"{name}.onnx"
    out = [("original", "reference", original, DISABLE_ALL, {})]

    def variant(label, kind, passes):
        path = workdir / f"{len(out)}.onnx"
        out.append((label, kind, path, DISABLE_ALL, optimize(original, path, passes)))

    variant("round trip", "control", [])
    for i, p in enumerate(PASSES):
        variant(f"+{p}", "cumulative", [*PASSES[: i + 1], "dce"])
    for p in PASSES:
        variant(f"-{p}", "leave-one-out", [q for q in PASSES if q != p] + ["dce"])
    out.append(("ORT extended", "reference", original, EXTENDED, {}))
    out.append(("ORT all", "reference", original, ENABLE_ALL, {}))
    return out


def digest(path, level):
    return hashlib.sha256(path.read_bytes()).hexdigest(), level


# Runs dropped at the start of each block, while the previous session's worker threads still spin.
BLOCK_SKIP = 3


def sample_ms(sessions, feed, warmup, rounds, block, seed=0):
    """Latency of every session in every round, as a (sessions, rounds) array.

    A round runs each session `block` times in a row, in a shuffled order, and keeps the median.
    With more than one intra-op thread, ORT's idle workers keep spinning for a while after a run,
    so the session timed next shares its cores with them: on 4 cores that made tiny_cnn 6x slower.
    Blocks longer than one run drop their first BLOCK_SKIP runs for that reason.
    """
    rng = np.random.default_rng(seed)
    for sess in sessions:
        for _ in range(warmup):
            run(sess, feed)
    skip = 0 if block == 1 else BLOCK_SKIP
    samples = np.empty((len(sessions), rounds))
    for i in range(rounds):
        for j in rng.permutation(len(sessions)):
            times = []
            for k in range(block):
                start = time.perf_counter_ns()
                run(sessions[j], feed)
                if k >= skip:
                    times.append((time.perf_counter_ns() - start) / 1e6)
            samples[j, i] = np.median(times)
    return samples


def bootstrap_medians(samples, boots=2000, seed=0):
    """Per-session medians of `boots` resamplings of the rounds, kept paired across sessions."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, samples.shape[1], (boots, samples.shape[1]))
    return np.median(samples[:, idx], axis=2)


def interval(values):
    lo, hi = np.percentile(values, [2.5, 97.5])
    return lo, hi


def ablate(name, args):
    started = datetime.now(timezone.utc).isoformat()
    with tempfile.TemporaryDirectory() as tmp:
        all_configs = configs(name, Path(tmp))

        # Identical files run identically; time each distinct one once.
        timed, same_as, first_with = [], {}, {}
        for i, (_, _, path, level, _) in enumerate(all_configs):
            key = digest(path, level)
            if key in first_with:
                same_as[i] = first_with[key]
            else:
                first_with[key] = i
                timed.append(i)

        # A pass can leave a model that is not valid ONNX (e.g. an opset raise that other ops do not
        # survive). That is a result too: it is reported, not timed.
        invalid = {}
        for i in timed:
            if all_configs[i][1] in VARIANTS:
                try:
                    onnx.checker.check_model(str(all_configs[i][2]), full_check=True)
                except onnx.checker.ValidationError as e:
                    invalid[i] = str(e).strip().splitlines()[0]
        invalid.update({i: invalid[j] for i, j in same_as.items() if j in invalid})
        timed = [i for i in timed if i not in invalid]

        sessions = [session(all_configs[i][2], all_configs[i][3], args.threads) for i in timed]
        feed = example_feed(name, sessions[0])
        nodes = {i: node_count(all_configs[i][2]) for i in first_with.values()}

        # Timing a model that computes something else would be meaningless.
        reference = run(sessions[0], feed)
        output_checks = {}
        for i, sess in zip(timed, sessions):
            out = run(sess, feed)
            output_checks[str(i)] = float(np.abs(reference - out).max())
            if not np.allclose(reference, out, atol=1e-4, rtol=1e-4):
                diff = float(np.abs(reference - out).max())
                raise SystemExit(f"{name}: {all_configs[i][0]} differs from the original (max abs diff {diff:.2e})")

        samples = sample_ms(sessions, feed, args.warmup, args.rounds, args.block, args.seed)
        config_records = [
            {"label": label, "kind": kind, "sha256": digest(path, level)[0],
             "ort_level": str(level), "rewrites": rewrites,
             "invalid": invalid.get(i, ""), "same_as": same_as.get(i)}
            for i, (label, kind, path, level, rewrites) in enumerate(all_configs)
        ]

    row_of = {i: k for k, i in enumerate(timed)}
    medians = np.median(samples, axis=1)
    boot = bootstrap_medians(samples, args.boots, args.seed)
    base = row_of[0]

    def row(i):
        return row_of[same_as.get(i, i)]

    def share(a, b):
        """Time `a` takes over `b`, as a percentage of the original's, with its interval."""
        point = (medians[row(a)] - medians[row(b)]) / medians[base] * 100
        return point, *interval((boot[row(a)] - boot[row(b)]) / boot[base] * 100)

    full = next(i for i, c in enumerate(all_configs) if c[0] == f"+{PASSES[-1]}")
    results = []
    previous = 1  # the round trip
    missing = (np.nan, np.nan, np.nan)
    for i, (label, kind, _, _, rewrites) in enumerate(all_configs):
        k = None if i in invalid else row(i)
        speedup, lo, hi = missing if k is None else (medians[base] / medians[k], *interval(boot[base] / boot[k]))
        if k is None:
            step = missing
        elif kind == "cumulative":
            step = missing if previous in invalid else share(previous, i)
        elif kind == "leave-one-out" and full not in invalid:
            step = share(i, full)  # time the pipeline loses without this pass
        elif kind == "control":
            step = share(0, i)
        else:
            step = missing
        if kind == "cumulative":
            previous = i
        results.append({
            "model": name,
            "threads": args.threads,
            "rounds": args.rounds,
            "block": args.block,
            "config": label,
            "kind": kind,
            "same_as": all_configs[same_as[i]][0] if i in same_as else "",
            "nodes": nodes[same_as.get(i, i)],
            "median_ms": np.nan if k is None else medians[k],
            "p90_ms": np.nan if k is None else np.percentile(samples[k], 90),
            "speedup": speedup,
            "speedup_lo": lo,
            "speedup_hi": hi,
            "step_pct": step[0],
            "step_lo": step[1],
            "step_hi": step[2],
            "rewrites": " ".join(f"{p}={n}" for p, n in rewrites.items()),
            "invalid": invalid.get(i, ""),
        })
    # Keep paired rounds and their configuration mapping, including file aliases. Summaries alone
    # cannot recover intervals for sums of passes, interactions, or alternative statistics.
    stem = args.results_dir / f"ablation-{name}-t{args.threads}"
    np.savez_compressed(stem.with_suffix(".samples.npz"), samples_ms=samples,
                        timed_config_indices=np.array(timed))
    source_paths = sorted((ROOT / "crates").rglob("*.rs")) + [
        ROOT / "Cargo.lock", Path(__file__), Path(__file__).with_name("bench.py"),
    ]
    input_path = ONNX_DIR / f"{name}.inputs.npz"
    metadata = {
        "schema_version": 1, "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "command": sys.argv, "model": name, "threads": args.threads,
        "warmup": args.warmup, "rounds": args.rounds, "block": args.block,
        "block_skip": 0 if args.block == 1 else BLOCK_SKIP,
        "seed": args.seed, "bootstrap_resamples": args.boots,
        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "platform": platform.platform(), "python": sys.version,
        "versions": {"numpy": np.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__},
        "lscpu": subprocess.run(["lscpu"], capture_output=True, text=True).stdout,
        "git_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                      capture_output=True, text=True).stdout.strip(),
        "git_status": subprocess.run(["git", "status", "--short"], cwd=ROOT,
                                      capture_output=True, text=True).stdout,
        "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in source_paths},
        "optimizer_sha256": hashlib.sha256(ONNX_OPT.read_bytes()).hexdigest(),
        "saved_input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest() if input_path.exists() else None,
        "feed_sha256": {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in feed.items()},
        "configurations": config_records, "timed_config_indices": timed,
        "output_max_abs_diff": output_checks, "atol": 1e-4, "rtol": 1e-4,
    }
    stem.with_suffix(".metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return results


def print_table(results):
    first = results[0]
    runs = f"{first['rounds']} rounds" + (f" of {first['block']} runs" if first["block"] > 1 else "")
    print(f"\n{first['model']}  (threads={first['threads']}, {runs}; step = % of original time, 95% CI)")
    print(f"  {'config':<24} {'nodes':>5} {'median ms':>10} {'speedup':>22} {'step %':>22}")
    for r in results:
        if r["invalid"]:
            print(f"  {r['config']:<24} {r['nodes']:>5}   invalid model: {r['invalid']}")
            continue
        speedup = f"{r['speedup']:.3f}x [{r['speedup_lo']:.3f}, {r['speedup_hi']:.3f}]"
        step = "" if np.isnan(r["step_pct"]) else f"{r['step_pct']:+.1f} [{r['step_lo']:+.1f}, {r['step_hi']:+.1f}]"
        same = f"  = {r['same_as']}" if r["same_as"] else ""
        print(f"  {r['config']:<24} {r['nodes']:>5} {r['median_ms']:>10.2f} {speedup:>22} {step:>22}{same}")


def main():
    parser = argparse.ArgumentParser(description="Times onnx-opt with each pass added and left out.")
    parser.add_argument("models", nargs="*", help="model names in models/onnx/ (default: all)")
    parser.add_argument("--threads", type=int, default=1, help="intra-op threads, 0 = ORT default")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--rounds", type=int, help="default: 200 for one run per round, 30 for blocks")
    parser.add_argument("--seed", type=int, default=0, help="shuffle and paired bootstrap seed")
    parser.add_argument("--boots", type=int, default=2000, help="bootstrap resamples")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR,
                        help="output directory for CSVs, paired samples and run metadata")
    parser.add_argument("--block", type=int,
                        help=f"runs per configuration per round (default: 1 at one thread, otherwise 13, "
                             f"of which the first {BLOCK_SKIP} are dropped)")
    args = parser.parse_args()
    if args.block is None:
        args.block = 1 if args.threads == 1 else 13
    if args.block != 1 and args.block <= BLOCK_SKIP:
        parser.error(f"--block must be 1 or more than {BLOCK_SKIP}")
    if args.rounds is None:
        args.rounds = 200 if args.block == 1 else 30
    if args.threads < 0 or args.warmup < 0 or args.rounds < 2 or args.boots < 1:
        parser.error("threads and warmup must be nonnegative; rounds >= 2 and boots >= 1")

    subprocess.run(["cargo", "build", "--release", "--quiet", "-p", "onnx-opt"], cwd=ROOT, check=True)
    names = args.models or sorted(
        p.name.removesuffix(".onnx") for p in ONNX_DIR.glob("*.onnx") if not p.name.endswith(".opt.onnx")
    )
    if not names:
        parser.error("no exported ONNX models found; run benchmark/export.sh first")
    args.results_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        results = ablate(name, args)
        print_table(results)
        path = args.results_dir / f"ablation-{name}-t{args.threads}.csv"
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        print(f"  wrote {path}")


if __name__ == "__main__":
    main()
