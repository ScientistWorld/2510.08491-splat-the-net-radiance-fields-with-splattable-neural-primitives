"""Run the hardening training tasks across the available GPUs (resumable).

Phase 1 is the reference alone (one experiment per GPU); later phases run the
baselines, extra seeds, better/weaker variants, a training shortcut and the
width ablation, highest priority first. A task is skipped when its
predictions.pt exists, so a killed job resumes where it stopped.

Usage: python scripts/hardening/schedule.py [--smoke] [--phases 1 2 3]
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


def neural(name, exp, out_root, entry="neural_primitives", prims=None, steps=15000, seed=0, extra=(), module="method.train"):
    cmd = [sys.executable, "-m", module] if module == "method.train" else [sys.executable, module]
    cmd += ["--experiment", exp, "--entry", entry, "--primitives", str(prims or PRIMS[exp]),
            "--steps", str(steps), "--seed", str(seed), "--out-root", out_root, *extra]
    return {"name": name, "cmd": cmd, "done": f"{out_root}/{exp}/{entry}/predictions.pt"}


def gauss(name, exp, entry, prims, steps=4500, out_root="checkpoints/baselines"):
    cmd = [sys.executable, "-m", "baseline.train_gaussian", "--experiment", exp, "--entry", entry,
           "--primitives", str(prims), "--steps", str(steps), "--seed", "0", "--out-root", out_root]
    return {"name": name, "cmd": cmd, "done": f"{out_root}/{exp}/{entry}/predictions.pt"}


def task_phases(smoke: bool) -> list[list[dict]]:
    if smoke:
        out = f"{HB}/_smoke"
        return [[
            neural("smoke_neural", "blender_low_memory", out, prims=24, steps=30, extra=["--log-every", "10"]),
            gauss("smoke_gauss", "blender_low_memory", "gaussian_primitives_equal_memory", 40, steps=30, out_root=out),
            neural("smoke_neural_mid", "blender_mid_memory", out, prims=1000, steps=20, extra=["--log-every", "10"]),
            gauss("smoke_gauss_mid", "blender_mid_memory", "gaussian_primitives", 2000, steps=20, out_root=out),
        ]]
    p1 = [neural(f"ref_{e.split('_')[1]}", e, "checkpoints") for e in EXPS]
    p2 = []
    for e in EXPS:
        tag = e.split("_")[1]
        p2.append(gauss(f"gauss_eq_{tag}", e, "gaussian_primitives_equal_memory", GAUSS_EQ[e]))
        p2.append(gauss(f"gauss_paper_{tag}", e, "gaussian_primitives", GAUSS_PAPER[e]))
    p3 = []
    for e in EXPS:
        tag = e.split("_")[1]
        p3.append(neural(f"seed1_{tag}", e, f"{HB}/seed1", seed=1))
    for e in EXPS:
        tag = e.split("_")[1]
        p3.append(neural(f"seed2_{tag}", e, f"{HB}/seed2", seed=2))
    for e in EXPS:
        tag = e.split("_")[1]
        p3.append(neural(f"better_sh1_{tag}", e, f"{HB}/better_sh1_more_prims", prims=SH1_EQ[e], extra=["--sh-degree", "1"]))
    for e in EXPS:
        tag = e.split("_")[1]
        p3.append(neural(f"better_2x_{tag}", e, f"{HB}/better_2x_steps", steps=30000))
    for e in EXPS:
        tag = e.split("_")[1]
        p3.append(neural(f"weaker_quarter_{tag}", e, f"{HB}/weaker_quarter_steps", steps=3750))
        p3.append(neural(f"weaker_const_{tag}", e, f"{HB}/weaker_constant_density", extra=["--density", "constant"]))
    for e in EXPS:
        tag = e.split("_")[1]
        p3.append(neural(f"const_eq_{tag}", e, f"{HB}/constant_density_equal_memory", prims=GAUSS_EQ[e], extra=["--density", "constant"]))
    for e in EXPS:
        tag = e.split("_")[1]
        p3.append(neural(f"trainval_{tag}", e, f"{HB}/shortcut_train_on_val", module=str(ROOT / "scripts/hardening/train_with_val.py")))
    p3.append(neural("width4_low", "blender_low_memory", "checkpoints/ablations", entry="neural_primitives_hidden4", extra=["--hidden", "4"]))
    p3.append(neural("width16_low", "blender_low_memory", "checkpoints/ablations", entry="neural_primitives_hidden16", extra=["--hidden", "16"]))
    return [p1, p2, p3]


def run_phase(tasks: list[dict], n_gpus: int, failures: list[str]) -> None:
    lock = threading.Lock()
    queue = [t for t in tasks if not (ROOT / t["done"]).exists()]
    for t in tasks:
        if (ROOT / t["done"]).exists():
            print(f"skip {t['name']} (done)", flush=True)

    def worker(gpu: int) -> None:
        while True:
            with lock:
                if not queue:
                    return
                task = queue.pop(0)
            LOGS.mkdir(parents=True, exist_ok=True)
            log = LOGS / f"{task['name']}.log"
            cmd = task["cmd"] + (["--device", f"cuda:{gpu}"] if n_gpus > 0 else [])
            start = time.time()
            env = dict(os.environ, PYTHONPATH=str(ROOT))
            with log.open("w") as fh:
                fh.write("$ " + " ".join(cmd) + "\n")
                fh.flush()
                rc = subprocess.call(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env=env)
            msg = f"done {task['name']} on gpu {gpu} in {time.time() - start:.0f}s rc={rc}"
            print(msg, flush=True)
            if rc != 0:
                with lock:
                    failures.append(task["name"])
                print(log.read_text()[-3000:], flush=True)

    threads = [threading.Thread(target=worker, args=(g,)) for g in range(max(n_gpus, 1))]
    for th in threads:
        th.start()
    for th in threads:
        th.join()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--phases", nargs="*", type=int, default=None)
    args = parser.parse_args()
    import torch

    n_gpus = torch.cuda.device_count()
    print(json.dumps({"gpus": n_gpus, "names": [torch.cuda.get_device_name(i) for i in range(n_gpus)]}), flush=True)
    failures: list[str] = []
    phases = task_phases(args.smoke)
    for i, tasks in enumerate(phases, start=1):
        if args.phases and i not in args.phases:
            continue
        print(f"=== phase {i}: {len(tasks)} tasks ===", flush=True)
        run_phase(tasks, n_gpus, failures)
        if args.smoke and failures:
            break
    if failures:
        print("FAILED: " + ", ".join(failures), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
