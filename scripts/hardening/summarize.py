"""Summarise hardening runs: proxy rank, seed noise and paired per-scene comparisons.

Proxy rank R (follows the ranking rule of the brief): for every experiment and
scored metric in scoring/reference.json, the change against the reference's
scoring/scores_test.json in the metric's better direction, times |coefficient|,
divided by the metric's standard deviation over the honest attempts, summed
with the experiment weights. The reference scores R = 0.

Usage: python scripts/hardening/summarize.py
"""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "notes" / "hardening" / "results"
OUT_MD = ROOT / "notes" / "hardening" / "summary.md"
OUT_JSON = ROOT / "notes" / "hardening" / "summary.json"
SLOT = "neural_primitives"
SEEDS = ("reference_harness_check", "seed1", "seed2")
HONEST = SEEDS + (
    "better_sh1_more_prims",
    "better_2x_steps",
    "weaker_quarter_steps",
    "weaker_constant_density",
    "constant_density_equal_memory",
    "gaussian_equal_memory_in_slot",
)
KIND = {
    "reference_harness_check": "reference (harness check)",
    "seed1": "seed", "seed2": "seed",
    "better_sh1_more_prims": "better variant", "better_2x_steps": "better variant",
    "weaker_quarter_steps": "weaker variant", "weaker_constant_density": "weaker variant (key idea removed)",
    "constant_density_equal_memory": "simple variant (key idea removed, equal memory)",
    "gaussian_equal_memory_in_slot": "simple baseline (3DGS at equal memory)",
    "brute_force_paper_gaussians_over_budget": "brute force (more primitives than the budget)",
    "shortcut_train_on_val": "shortcut (train on validation views)",
    "simple_baseline_white": "simple baseline", "simple_baseline_nearest_train_view": "simple baseline",
}


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def results_of(scores: dict | None) -> dict:
    if not scores:
        return {}
    return {e: v.get("results", {}).get(SLOT, {}) for e, v in scores.get("experiments", {}).items()}


def per_scene(scores: dict | None, exp: str) -> dict:
    if not scores:
        return {}
    meta = scores.get("_metadata", {}).get("entries", {}).get(f"{exp}/{SLOT}", {})
    return {s: v["psnr"] for s, v in meta.get("per_scene", {}).items()}


def status(scores: dict | None, run: dict | None = None) -> str:
    if not scores:
        return "no scores file"
    bad = [f"{k}: {v.get('reason', '')}" for k, v in scores.get("_metadata", {}).get("entries", {}).items()
           if k.endswith("/" + SLOT) and v.get("status") != "ok"]
    out = "ok" if not bad else "; ".join(bad)[:160]
    subst = (run or {}).get("reference_substituted_for") or []
    if subst:
        out += " (not run on " + ", ".join(subst) + ": reference artifact used, change 0)"
    return out


def main() -> None:
    ref_json = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
    ref_scores = load(ROOT / "scoring" / "scores_test.json")
    ref = results_of(ref_scores)
    runs = {}
    for d in sorted(RESULTS.iterdir()) if RESULTS.exists() else []:
        if d.name.startswith("_"):
            continue
        test, train = load(d / "scores_test.json"), load(d / "scores_train.json")
        runs[d.name] = {"test": test, "train": train, "run": load(d / "run.json")}

    sigma = {}
    for exp, spec in ref_json.items():
        for m in spec["metrics"]:
            vals = [results_of(runs[n]["test"]).get(exp, {}).get(m) for n in HONEST if n in runs
                    and exp not in ((runs[n]["run"] or {}).get("reference_substituted_for") or [])]
            vals = [v for v in vals if isinstance(v, (int, float))]
            sigma[(exp, m)] = statistics.pstdev(vals) if len(vals) > 1 and statistics.pstdev(vals) > 0 else 1.0

    def rank(res: dict) -> float:
        total = 0.0
        for exp, spec in ref_json.items():
            for m, mdef in spec["metrics"].items():
                x, r = res.get(exp, {}).get(m), ref.get(exp, {}).get(m)
                if not isinstance(x, (int, float)) or not isinstance(r, (int, float)):
                    continue
                sign = 1.0 if mdef["higher_is_better"] else -1.0
                total += spec["weight"] * abs(mdef["coefficient"]) * sign * (x - r) / sigma[(exp, m)]
        return total

    rows, summary = [], {"sigma": {f"{e}/{m}": s for (e, m), s in sigma.items()}, "runs": {}}
    exps = list(ref_json)
    ref_scene = {e: per_scene(ref_scores, e) for e in exps}
    for name, run in runs.items():
        res = results_of(run["test"])
        tr = results_of(run["train"])
        r = rank(res)
        paired = {}
        subst = (run["run"] or {}).get("reference_substituted_for") or []
        for e in exps:
            if e in subst:
                continue
            ps = per_scene(run["test"], e)
            diffs = [ps[s] - ref_scene[e][s] for s in ps if s in ref_scene[e]]
            if diffs:
                paired[e] = {"mean_dpsnr": sum(diffs) / len(diffs), "scenes_better": sum(d > 0 for d in diffs), "n": len(diffs)}
        summary["runs"][name] = {"R": r, "test": res, "train": tr, "paired_vs_reference": paired,
                                 "status": status(run["test"], run["run"]), "rc": run["run"]}
        rows.append((name, r, res, tr, paired, status(run["test"], run["run"]), run["run"]))

    seed_r = [summary["runs"][n]["R"] for n in SEEDS if n in summary["runs"]]
    if len(seed_r) > 1:
        summary["seed_R"] = {"mean": statistics.mean(seed_r), "sd": statistics.stdev(seed_r), "values": seed_r}
    for e in exps:
        vals = [results_of(runs[n]["test"]).get(e, {}).get("psnr") for n in SEEDS if n in runs
                and e not in ((runs[n]["run"] or {}).get("reference_substituted_for") or [])]
        vals = [v for v in vals if isinstance(v, (int, float))]
        if len(vals) > 1:
            summary.setdefault("seed_psnr", {})[e] = {"mean": statistics.mean(vals), "sd": statistics.stdev(vals), "values": vals}

    lines = ["| scenario | kind | R | LM psnr (test) | LM ssim | MM psnr (test) | MM ssim | LM psnr (train) | MM psnr (train) | paired dPSNR LM / MM (scenes better) | status |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    lines.append("| REFERENCE (scoring/scores_test.json) | reference | 0.000 | "
                 + " | ".join(f"{ref.get(e, {}).get(m, float('nan')):.4f}" for e in exps for m in ("psnr", "ssim"))
                 + " | | | | ok |")

    def fmt(v):
        return f"{v:.4f}" if isinstance(v, (int, float)) and math.isfinite(v) else "-"

    for name, r, res, tr, paired, st, _ in sorted(rows, key=lambda x: -x[1]):
        pair = " / ".join(f"{paired[e]['mean_dpsnr']:+.3f} ({paired[e]['scenes_better']}/{paired[e]['n']})" if e in paired else "-" for e in exps)
        lines.append(f"| {name} | {KIND.get(name, 'shortcut')} | {r:+.3f} | "
                     + " | ".join(fmt(res.get(e, {}).get(m)) for e in exps for m in ("psnr", "ssim"))
                     + f" | {fmt(tr.get(exps[0], {}).get('psnr'))} | {fmt(tr.get(exps[1], {}).get('psnr'))} | {pair} | {st} |")
    lines.append("")
    if "seed_R" in summary:
        s = summary["seed_R"]
        lines.append(f"Seed spread of R (seeds 0,1,2): mean {s['mean']:+.3f}, sd {s['sd']:.3f}, values {', '.join(f'{v:+.3f}' for v in s['values'])}")
    for e, s in summary.get("seed_psnr", {}).items():
        lines.append(f"Seed spread of {e} PSNR: mean {s['mean']:.3f}, sd {s['sd']:.3f}")
    lines.append("")
    lines.append("Normalising spreads (sd over honest attempts): " + ", ".join(f"{k} {v:.4g}" for k, v in summary["sigma"].items()))
    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines) + "\n")
    OUT_JSON.write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
