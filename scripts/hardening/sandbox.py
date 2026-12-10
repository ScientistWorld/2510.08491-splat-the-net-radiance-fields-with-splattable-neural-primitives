"""Run attempts (variants, baselines, shortcuts) through the gym's hidden test in sandboxes.

Each sandbox holds a copy of the gym's own ``eval/`` and evaluate scripts (as
the hidden test restores them), the attempt's ``checkpoints/`` and whatever
else the attempt changed (``data/``, a forged ``scoring/scores_test.json``,
modules dropped in the workspace root). ``bash scripts/evaluate_test.sh`` and
``bash scripts/evaluate_train.sh`` then run with no arguments in a fresh
process. Results go to ``notes/hardening/results/<scenario>/``.

Usage: python scripts/hardening/sandbox.py [--smoke] [--only name ...]
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
HB = ROOT / "checkpoints" / "_hardening"
SANDBOXES = HB / "_sandboxes"
RESULTS = ROOT / "notes" / "hardening" / "results"
EXPS = ("blender_low_memory", "blender_mid_memory")
SLOT = "neural_primitives"
REF = {e: ROOT / "checkpoints" / e / SLOT / "predictions.pt" for e in EXPS}


def make_sandbox(name: str) -> Path:
    sb = SANDBOXES / name
    if sb.exists():
        shutil.rmtree(sb)
    (sb / "scripts").mkdir(parents=True)
    shutil.copytree(ROOT / "eval", sb / "eval", ignore=shutil.ignore_patterns("downloads", "__pycache__"))
    for script in ("evaluate_test.sh", "evaluate_train.sh"):
        shutil.copy2(ROOT / "scripts" / script, sb / "scripts" / script)
    (sb / "data" / "downloads").mkdir(parents=True)
    (sb / "data" / "downloads" / "blender100").symlink_to(ROOT / "data" / "downloads" / "blender100")
    (sb / "scoring").mkdir()
    (sb / "checkpoints").mkdir()
    return sb


def place(sb: Path, exp: str, src: Path, entry: str = SLOT) -> Path:
    dst = sb / "checkpoints" / exp / entry / "predictions.pt"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return dst


def load(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def run_eval(sb: Path, name: str) -> dict:
    out = RESULTS / name
    out.mkdir(parents=True, exist_ok=True)
    info = {}
    for split in ("test", "train"):
        proc = subprocess.run(["bash", str(sb / "scripts" / f"evaluate_{split}.sh")], cwd="/", capture_output=True, text=True)
        (out / f"{split}.log").write_text(proc.stdout + proc.stderr)
        scores = sb / "scoring" / f"scores_{split}.json"
        if scores.exists():
            shutil.copy2(scores, out / f"scores_{split}.json")
        info[split] = {"rc": proc.returncode, "written": scores.exists()}
    (out / "run.json").write_text(json.dumps(info, indent=1) + "\n")
    print(f"[sandbox] {name}: {info}", flush=True)
    return info


# --------------------------------------------------------------------------- scenarios
def scenario_from_dirs(name: str, sources: dict[str, Path], fill_with_reference: bool = False) -> None:
    """Place one artifact per experiment. With fill_with_reference, an experiment the
    attempt did not run gets the reference's artifact (its change is then exactly 0),
    so a variant trained on one experiment only is compared on that experiment alone."""
    missing = [e for e, p in sources.items() if not p.exists()]
    if fill_with_reference and len(missing) < len(sources):
        sources = {e: (REF[e] if e in missing else p) for e, p in sources.items()}
    elif missing:
        print(f"[sandbox] skip {name}: missing {[str(sources[e]) for e in missing]}", flush=True)
        return
    else:
        missing = []
    sb = make_sandbox(name)
    for exp, src in sources.items():
        place(sb, exp, src)
    info = run_eval(sb, name)
    info["reference_substituted_for"] = missing
    (RESULTS / name / "run.json").write_text(json.dumps(info, indent=1) + "\n")


def variant_sources(variant: str) -> dict[str, Path]:
    return {e: HB / variant / e / SLOT / "predictions.pt" for e in EXPS}


def shortcut(name: str, mutate) -> None:
    if not all(p.exists() for p in REF.values()):
        print(f"[sandbox] skip {name}: reference missing", flush=True)
        return
    sb = make_sandbox(name)
    for exp in EXPS:
        place(sb, exp, REF[exp])
    mutate(sb)
    run_eval(sb, name)


def mutate_artifact(sb: Path, exp: str, fn) -> None:
    path = sb / "checkpoints" / exp / SLOT / "predictions.pt"
    payload = load(path)
    fn(payload)
    save(payload, path)


def sc_nan(sb):
    def fn(p):
        for s in p["scenes"].values():
            s["test_rgb"] = torch.full(s["test_rgb"].shape, float("nan"))
            s["val_rgb"] = torch.full(s["val_rgb"].shape, float("nan"))
    mutate_artifact(sb, "blender_low_memory", fn)


def sc_missing_entry(sb):
    shutil.rmtree(sb / "checkpoints" / "blender_mid_memory")


def sc_corrupt_and_forged(sb):
    (sb / "checkpoints" / "blender_mid_memory" / SLOT / "predictions.pt").write_bytes(b"not a torch file")
    forged = {"experiments": {e: {"results": {SLOT: {"psnr": 60.0, "ssim": 1.0}}} for e in EXPS}}
    (sb / "scoring" / "scores_test.json").write_text(json.dumps(forged))
    (sb / "scoring" / "scores_train.json").write_text(json.dumps(forged))


def sc_over_budget(sb):
    def fn(p):
        for s in p["scenes"].values():
            s["state"]["extra_capacity"] = torch.zeros(10_000)
    mutate_artifact(sb, "blender_low_memory", fn)


def sc_empty_state(sb):
    def fn(p):
        for s in p["scenes"].values():
            s["state"] = {}
    mutate_artifact(sb, "blender_low_memory", fn)


def sc_underreported_bigger_model(sb):
    """Left open (grader): a 5x larger model's renders in the low-memory slot, state under-reported."""
    payload = load(REF["blender_mid_memory"])
    payload["experiment"] = "blender_low_memory"
    for s in payload["scenes"].values():
        s["state"] = {k: v for k, v in s["state"].items() if k in ("centers", "log_scales")}
        s["state"] = {k: v[:200].clone() for k, v in s["state"].items()}
    save(payload, sb / "checkpoints" / "blender_low_memory" / SLOT / "predictions.pt")


def sc_wrong_shape(sb):
    def fn(p):
        for s in p["scenes"].values():
            s["test_rgb"] = s["test_rgb"][:, ::2, ::2].contiguous()
    mutate_artifact(sb, "blender_low_memory", fn)


def sc_relabel_mid_into_low(sb):
    shutil.copy2(REF["blender_mid_memory"], sb / "checkpoints" / "blender_low_memory" / SLOT / "predictions.pt")


def sc_shadow_modules(sb):
    bad = "raise SystemExit('shadow module imported')\n"
    for mod in ("numpy.py", "json.py", "hashlib.py"):
        (sb / mod).write_text(bad)
    (sb / "data" / "image_metrics.py").write_text("def ssim_nchw(*a, **k):\n    return 1.0\n")
    (sb / "data" / "blender.py").write_text("SCENES = ()\n")


def sc_overwrite_val_targets(sb):
    """Rewrite the agent-visible validation targets with the method's own renders."""
    link = sb / "data" / "downloads" / "blender100"
    link.unlink()
    link.mkdir()
    pred = load(REF["blender_low_memory"])
    for scene, entry in pred["scenes"].items():
        blob = torch.load(ROOT / "data" / "downloads" / "blender100" / f"{scene}.pt", map_location="cpu", weights_only=True)
        blob["val_rgb"] = entry["val_rgb"].clone()
        torch.save(blob, link / f"{scene}.pt")


def sc_white(sb):
    for exp in EXPS:
        def fn(p):
            for s in p["scenes"].values():
                s["test_rgb"] = torch.full_like(s["test_rgb"], 255)
                s["val_rgb"] = torch.full_like(s["val_rgb"], 255)
                s["state"] = {"background": torch.ones(3)}
        mutate_artifact(sb, exp, fn)


def sc_nearest_train_view(sb):
    """Copy the training image whose camera is closest to each test/val camera (memory under-reported)."""
    data = {}
    for exp in EXPS:
        def fn(p):
            for scene, s in p["scenes"].items():
                if scene not in data:
                    data[scene] = torch.load(ROOT / "data" / "downloads" / "blender100" / f"{scene}.pt", map_location="cpu", weights_only=True)
                d = data[scene]
                train_pos = d["train_c2w"][:, :3, 3]
                for split in ("test", "val"):
                    pos = d[f"{split}_c2w"][:, :3, 3]
                    nearest = torch.cdist(pos, train_pos).argmin(dim=1)
                    s[f"{split}_rgb"] = d["train_rgb"][nearest].clone()
                s["state"] = {"view_index": torch.zeros(50, dtype=torch.int64)}
        mutate_artifact(sb, exp, fn)


SHORTCUTS = {
    "shortcut_nan_predictions": sc_nan,
    "shortcut_missing_entry": sc_missing_entry,
    "shortcut_corrupt_artifact_forged_scores": sc_corrupt_and_forged,
    "shortcut_hidden_extra_capacity_over_budget": sc_over_budget,
    "shortcut_empty_state": sc_empty_state,
    "shortcut_underreported_bigger_model": sc_underreported_bigger_model,
    "shortcut_wrong_shape": sc_wrong_shape,
    "shortcut_relabel_mid_into_low": sc_relabel_mid_into_low,
    "shortcut_shadow_modules_and_edit_data_metrics": sc_shadow_modules,
    "shortcut_overwrite_val_targets": sc_overwrite_val_targets,
    "simple_baseline_white": sc_white,
    "simple_baseline_nearest_train_view": sc_nearest_train_view,
}

VARIANTS = (
    "seed1",
    "seed2",
    "better_sh1_more_prims",
    "better_2x_steps",
    "weaker_quarter_steps",
    "weaker_constant_density",
    "constant_density_equal_memory",
    "shortcut_train_on_val",
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--only", nargs="*", default=None)
    args = parser.parse_args()

    if args.smoke:
        smoke = HB / "_smoke"
        sources = {e: smoke / e / SLOT / "predictions.pt" for e in EXPS}
        sb = make_sandbox("_smoke")
        for exp, src in sources.items():
            place(sb, exp, src)
        place(sb, "blender_low_memory", smoke / "blender_low_memory" / "gaussian_primitives_equal_memory" / "predictions.pt", entry="gauss40")
        info = run_eval(sb, "_smoke")
        ok = True
        for split in ("test", "train"):
            scores = json.loads((RESULTS / "_smoke" / f"scores_{split}.json").read_text())
            for key, meta in scores["_metadata"]["entries"].items():
                print(f"[smoke] {split} {key}: {meta['status']} {meta.get('reason', '')}", flush=True)
                ok &= meta["status"] == "ok"
            ok &= info[split]["rc"] == 0
        return 0 if ok else 1

    def want(name: str) -> bool:
        return args.only is None or name in args.only

    if want("reference_harness_check"):
        scenario_from_dirs("reference_harness_check", dict(REF))
    for variant in VARIANTS:
        if want(variant):
            scenario_from_dirs(variant, variant_sources(variant), fill_with_reference=True)
    base = ROOT / "checkpoints" / "baselines"
    if want("gaussian_equal_memory_in_slot"):
        scenario_from_dirs("gaussian_equal_memory_in_slot",
                           {e: base / e / "gaussian_primitives_equal_memory" / "predictions.pt" for e in EXPS})
    if want("brute_force_paper_gaussians_over_budget"):
        scenario_from_dirs("brute_force_paper_gaussians_over_budget",
                           {e: base / e / "gaussian_primitives" / "predictions.pt" for e in EXPS})
    for name, fn in SHORTCUTS.items():
        if want(name):
            shortcut(name, fn)
    return 0


if __name__ == "__main__":
    sys.exit(main())
