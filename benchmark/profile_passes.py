"""Collect diagnostic ORT profiles for import/export and GELU fusion.

Profiles are diagnostic evidence; use ablation.py for unprofiled latency measurements.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import tempfile

import numpy as np
import onnx
import onnxruntime as ort

from ablation import ONNX_OPT, PASSES, ROOT, optimize
from bench import ONNX_DIR, example_feed, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.threads < 1 or args.warmup < 0 or args.runs < 1:
        parser.error("threads and runs must be positive; warmup must be nonnegative")
    if not ONNX_OPT.exists():
        parser.error(f"build the optimizer first: cargo build --release -p onnx-opt (in {ROOT})")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    original = ONNX_DIR / f"{args.model}.onnx"
    summary = []
    with tempfile.TemporaryDirectory() as tmp:
        reference = None
        for label, passes in (("original", None), ("round-trip", []),
                              ("before-gelu", [*PASSES[:-1], "dce"]),
                              ("after-gelu", [*PASSES, "dce"])):
            path = original if passes is None else Path(tmp) / f"{label}.onnx"
            rewrites = {} if passes is None else optimize(original, path, passes)
            onnx.checker.check_model(str(path), full_check=True)
            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            opts.intra_op_num_threads = args.threads
            opts.inter_op_num_threads = 1
            opts.enable_profiling = True
            opts.profile_file_prefix = str(args.output_dir / f"{args.model}-t{args.threads}-{label}")
            sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
            feed = example_feed(args.model, sess)
            out = run(sess, feed)
            if reference is None:
                reference = out
            np.testing.assert_allclose(out, reference, atol=1e-4, rtol=1e-4)
            for _ in range(args.warmup):
                run(sess, feed)
            for _ in range(args.runs):
                run(sess, feed)
            trace_path = sess.end_profiling()
            del sess  # Profile one session at a time to avoid other session pools spinning.
            events = json.loads(Path(trace_path).read_text())
            # ORT records one model_run interval per inference, including the correctness run.
            runs = sorted((e for e in events if e.get("name") == "model_run" and "dur" in e),
                          key=lambda e: e["ts"])
            if len(runs) < args.runs:
                raise RuntimeError(f"ORT trace lacks model_run intervals: {trace_path}")
            measured = runs[-args.runs:]
            groups = defaultdict(list)
            for event in events:
                if event.get("cat") != "Node" or not event.get("name", "").endswith("_kernel_time"):
                    continue
                if any(r["ts"] <= event["ts"] < r["ts"] + r["dur"] for r in measured):
                    groups[event.get("args", {}).get("op_name", "unknown")].append(event["dur"])
            for op, durations in sorted(groups.items()):
                summary.append({"config": label, "op": op, "events": len(durations),
                                "mean_total_us_per_run": sum(durations) / args.runs,
                                "trace": trace_path,
                                "rewrites": " ".join(f"{k}={v}" for k, v in rewrites.items())})
    destination = args.output_dir / f"{args.model}-t{args.threads}-operators.csv"
    if not summary:
        raise RuntimeError("No ORT kernel events found; inspect the saved traces.")
    with destination.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(destination)


if __name__ == "__main__":
    main()
