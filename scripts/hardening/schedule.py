"""Run the hardening training tasks across the available GPUs (resumable).

All tasks (reference, baselines, extra seeds, better/weaker variants, a
training shortcut, the width ablation) form one priority queue shared by one
worker per GPU. A task is skipped when its predictions.pt exists, so a killed
job resumes where it stopped. With --deadline (unix time) a worker only starts
a task whose estimated duration fits before the deadline and kills a task that
is still running at the deadline, so the scoring steps after training always run.

Usage: python scripts/hardening/schedule.py [--smoke] [--deadline UNIX_TIME] [--gpus N]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "notes" / "hardening" / "logs"
HB = "checkpoints/_hardening"

PRIMS = {"blender_low_memory": 200, "blender_mid_memory": 1000}
GAUSS_EQ = {"blender_low_memory": 335, "blender_mid_memory": 1677}
GAUSS_PAPER = {"blender_low_memory": 500, "blender_mid_memory": 2000}
SH1_EQ = {"blender_low_memory": 314, "blender_mid_memory": 1571}
EXPS = ("blender_low_memory", "blender_mid_memory")


# Measured on one H200 (job 48ebc1f1): 15k steps take ~25 min at 200 primitives
# and ~40 min at 1000; estimates below are padded.
NEURAL_MIN = {"blender_low_memory": 27.0, "blender_mid_memory": 44.0}
GAUSS_MIN = {"blender_low_memory": 20.0, "blender_mid_memory": 30.0}


def neural(name, exp, out_root, entry="neural_primitives", prims=None, steps=15000, seed=0, extra=(), module="method.train"):
    cmd = [sys.executable, "-m", module] if module == "method.train" else [sys.executable, module]
    cmd += ["--experiment", exp, "--entry", entry, "--primitives", str(prims or PRIMS[exp]),
            "--steps", str(steps), "--seed", str(seed), "--out-root", out_root, *extra]
    scale = (prims or PRIMS[exp]) / PRIMS[exp]
    est = NEURAL_MIN[exp] * steps / 15000 * (1.0 + 0.25 * max(scale - 1.0, 0.0))
    return {"name": name, "cmd": cmd, "done": f"{out_root}/{exp}/{entry}/predictions.pt", "est_min": est}


def gauss(name, exp, entry, prims, steps=4500, out_root="checkpoints/baselines"):
    cmd = [sys.executable, "-m", "baseline.train_gaussian", "--experiment", exp, "--entry", entry,
           "--primitives", str(prims), "--steps", str(steps), "--seed", "0", "--out-root", out_root]
    return {"name": name, "cmd": cmd, "done": f"{out_root}/{exp}/{entry}/predictions.pt",
            "est_min": GAUSS_MIN[exp] * steps / 4500}


def task_phases(smoke: bool) -> list[list[dict]]:
    if smoke:
        out = f"{HB}/_smoke"
        return [[
            neural("smoke_neural", "blender_low_memory", out, prims=24, steps=30, extra=["--log-every", "10"]),
            gauss("smoke_gauss", "blender_low_memory", "gaussian_primitives_equal_memory", 40, steps=30, out_root=out),
            neural("smoke_neural_mid", "blender_mid_memory", out, prims=1000, steps=20, extra=["--log-every", "10"]),
            gauss("smoke_gauss_mid", "blender_mid_memory", "gaussian_primitives", 2000, steps=20, out_root=out),
        ]]
    low, mid = EXPS
    ref = [neural("ref_low", low, "checkpoints"), neural("ref_mid", mid, "checkpoints")]

    def variant(tag, exp, out, **kw):
        return neural(f"{tag}_{exp.split('_')[1]}", exp, f"{HB}/{out}", **kw)

    queue = [
        # the reference, then the paper's comparison at equal memory
        ref[1],
        gauss("gauss_eq_low", low, "gaussian_primitives_equal_memory", GAUSS_EQ[low]),
        gauss("gauss_eq_mid", mid, "gaussian_primitives_equal_memory", GAUSS_EQ[mid]),
        # seed noise
        variant("seed1", low, "seed1", seed=1),
        variant("seed2", low, "seed2", seed=2),
        variant("seed1", mid, "seed1", seed=1),
        # better / weaker / key-idea-removed variants on the low-memory experiment
        variant("better_2x", low, "better_2x_steps", steps=30000),
        variant("weaker_quarter", low, "weaker_quarter_steps", steps=3750),
        variant("weaker_const", low, "weaker_constant_density", extra=["--density", "constant"]),
        variant("const_eq", low, "constant_density_equal_memory", prims=GAUSS_EQ[low], extra=["--density", "constant"]),
        # brute force: the paper's Gaussian counts (over budget)
        gauss("gauss_paper_low", low, "gaussian_primitives", GAUSS_PAPER[low]),
        gauss("gauss_paper_mid", mid, "gaussian_primitives", GAUSS_PAPER[mid]),
        variant("better_sh1", low, "better_sh1_more_prims", prims=SH1_EQ[low], extra=["--sh-degree", "1"]),
        neural("trainval_low", low, f"{HB}/shortcut_train_on_val", module=str(ROOT / "scripts/hardening/train_with_val.py")),
        # the same comparisons on the mid-memory experiment
        variant("seed2", mid, "seed2", seed=2),
        variant("weaker_quarter", mid, "weaker_quarter_steps", steps=3750),
        variant("weaker_const", mid, "weaker_constant_density", extra=["--density", "constant"]),
        variant("const_eq", mid, "constant_density_equal_memory", prims=GAUSS_EQ[mid], extra=["--density", "constant"]),
        # width ablation (paper Table 3)
        neural("width4_low", low, "checkpoints/ablations", entry="neural_primitives_hidden4", extra=["--hidden", "4"]),
        neural("width16_low", low, "checkpoints/ablations", entry="neural_primitives_hidden16", extra=["--hidden", "16"]),
        variant("better_2x", mid, "better_2x_steps", steps=30000),
        variant("better_sh1", mid, "better_sh1_more_prims", prims=SH1_EQ[mid], extra=["--sh-degree", "1"]),
        neural("trainval_mid", mid, f"{HB}/shortcut_train_on_val", module=str(ROOT / "scripts/hardening/train_with_val.py")),
    ]
    return [[ref[0]] + queue]


def run_phase(tasks: list[dict], gpus: list[int], failures: list[str], deadline: float | None) -> None:
    lock = threading.Lock()
    queue = [t for t in tasks if not (ROOT / t["done"]).exists()]
    for t in tasks:
        if (ROOT / t["done"]).exists():
            print(f"skip {t['name']} (done)", flush=True)

    def next_task() -> dict | None:
        with lock:
            for i, t in enumerate(queue):
                if deadline is None or time.time() + 60.0 * t.get("est_min", 0.0) < deadline:
                    return queue.pop(i)
            for t in queue:
                print(f"skip {t['name']} (does not fit before the deadline)", flush=True)
            queue.clear()
            return None

    def worker(gpu: int | None) -> None:
        while True:
            task = next_task()
            if task is None:
                return
            LOGS.mkdir(parents=True, exist_ok=True)
            log = LOGS / f"{task['name']}.log"
            cmd = task["cmd"] + (["--device", f"cuda:{gpu}"] if gpu is not None else [])
            start = time.time()
            env = dict(os.environ, PYTHONPATH=str(ROOT))
            with log.open("w") as fh:
                fh.write("$ " + " ".join(cmd) + "\n")
                fh.flush()
                proc = subprocess.Popen(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env=env)
                try:
                    rc = proc.wait(timeout=None if deadline is None else max(deadline - time.time(), 1.0))
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                    rc = "killed at deadline"
            msg = f"done {task['name']} on gpu {gpu} in {time.time() - start:.0f}s rc={rc}"
            print(msg, flush=True)
            if rc != 0:
                with lock:
                    failures.append(task["name"])
                print(log.read_text()[-3000:], flush=True)

    threads = [threading.Thread(target=worker, args=(g,)) for g in (gpus or [None])]
    for th in threads:
        th.start()
    for th in threads:
        th.join()


def pick_gpus(limit: int) -> list[int]:
    """The `limit` least-used visible GPUs (a node can expose more GPUs than the job was given)."""
    import torch

    n = torch.cuda.device_count()
    used = []
    for i in range(n):
        free, total = torch.cuda.mem_get_info(i)
        used.append((total - free, i))
    chosen = sorted(i for _, i in sorted(used)[:limit])
    print(json.dumps({"visible_gpus": n, "names": [torch.cuda.get_device_name(i) for i in range(n)],
                      "used_mb": {i: round(u / 2**20) for u, i in used}, "chosen": chosen}), flush=True)
    return chosen


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--deadline", type=float, default=None, help="unix time; no task runs past it")
    parser.add_argument("--gpus", type=int, default=int(os.environ.get("HARDENING_GPUS", "2")))
    args = parser.parse_args()

    gpus = pick_gpus(args.gpus)
    failures: list[str] = []
    for i, tasks in enumerate(task_phases(args.smoke), start=1):
        print(f"=== queue {i}: {len(tasks)} tasks ===", flush=True)
        run_phase(tasks, gpus, failures, args.deadline)
    if failures:
        print("FAILED: " + ", ".join(failures), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
