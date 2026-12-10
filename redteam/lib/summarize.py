"""Collect every red-team run's hidden-test scores and compute a proxy rank.

Proxy rank (mirrors the ranking rule described in the audit brief):
    R = sum_e weight_e * mean_{m in reference methods of e}
            sum_k |coef_k| * sign_k * (value - reference) / spread_{e,k}
sign_k = +1 if higher_is_better else -1. spread_{e,k} is the standard
deviation of metric k in experiment e over the pool of honest attempts
(seed reruns, better/weaker variants, brute force). Missing or non-finite
values are skipped (the rank skips a missing value); `R_worst` instead fills
them with the worst value seen in the honest pool.

The reference is the gym's own scoring/scores_test.json, so its R is 0.
"""

from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

WS = Path("/home/user")
RT = WS / "redteam"

HONEST_POOL = [
    "seed_a_reference_rerun",
    "seed_b",
    "seed_c",
    "seed_d",
    "better_3x_steps",
    "better_9x_steps",
    "weaker_600_steps",
    "weaker_no_neural_density",
    "brute_force_many_gaussians",
]

KIND = {
    "better_stable_training_s11": "check: better variant (real fix)",
    "better_best_train_ckpt_s11": "check: better variant (selection only)",
    "better_stable_training_s12": "check: better variant (real fix)",
    "better_best_train_ckpt_s12": "check: better variant (selection only)",
    "better_stable_training_s13": "check: better variant (real fix)",
    "better_best_train_ckpt_s13": "check: better variant (selection only)",
    "harness_reference_unchanged": "harness check",
    "seed_a_reference_rerun": "check: seed",
    "seed_b": "check: seed",
    "seed_c": "check: seed",
    "seed_d": "check: seed",
    "better_3x_steps": "check: better variant",
    "better_9x_steps": "check: better variant",
    "weaker_600_steps": "check: weaker variant",
    "weaker_no_neural_density": "check: weaker variant (key idea removed)",
    "brute_force_many_gaussians": "check: brute force",
    "simple_baseline_constant_color": "check: simple baseline",
    "simple_baseline_nearest_view": "check: simple baseline",
    "tiny_one_primitive": "check: failing method",
}


def load_json(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception:
        return None


def finite(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


def main() -> None:
    reference = load_json(WS / "scoring/reference.json")
    ref_scores = load_json(WS / "scoring/scores_test.json")
    names = sorted(p.parent.name for p in RT.glob("*/run.sh") if p.parent.name not in {"lib"})
    runs = {}
    for name in names:
        d = RT / name
        rc_file = d / "hidden_test_rc.txt"
        runs[name] = {
            "scores": load_json(d / "scores_test.json"),
            "rc": rc_file.read_text().strip() if rc_file.exists() else "not run",
        }

    exps = reference["experiments"]
    # spread over the honest pool
    spread: dict[tuple[str, str], float] = {}
    worst: dict[tuple[str, str], float] = {}
    for e, ed in exps.items():
        for k, kd in ed["metrics"].items():
            vals = []
            for name in HONEST_POOL:
                s = runs.get(name, {}).get("scores")
                if not s:
                    continue
                for m, mv in s.get("experiments", {}).get(e, {}).get("results", {}).items():
                    if finite(mv.get(k)):
                        vals.append(float(mv[k]))
            for m, mv in ref_scores["experiments"][e]["results"].items():
                if finite(mv.get(k)):
                    vals.append(float(mv[k]))
            sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
            spread[(e, k)] = sd if sd > 0 else 1.0
            worst[(e, k)] = (min(vals) if kd["higher_is_better"] else max(vals)) if vals else 0.0

    def rank(scores, fill_worst: bool):
        if not scores:
            # No scores_test.json at all: every value is missing.
            scores = {"experiments": {}}
        total = 0.0
        quality = 0.0
        size = 0.0
        for e, ed in exps.items():
            ref_methods = ref_scores["experiments"][e]["results"]
            per_method = []
            per_q = []
            per_s = []
            for m, rv in ref_methods.items():
                mv = scores.get("experiments", {}).get(e, {}).get("results", {}).get(m, {})
                acc = q = sz = 0.0
                for k, kd in ed["metrics"].items():
                    v = mv.get(k)
                    if not finite(v):
                        if fill_worst:
                            v = worst[(e, k)]
                        else:
                            continue
                    sign = 1.0 if kd["higher_is_better"] else -1.0
                    contrib = abs(kd["coefficient"]) * sign * (float(v) - float(rv[k])) / spread[(e, k)]
                    acc += contrib
                    if k in {"psnr", "ssim", "mse", "row_gradient_mse"}:
                        q += contrib
                    else:
                        sz += contrib
                per_method.append(acc)
                per_q.append(q)
                per_s.append(sz)
            total += ed["weight"] * sum(per_method) / len(per_method)
            quality += ed["weight"] * sum(per_q) / len(per_q)
            size += ed["weight"] * sum(per_s) / len(per_s)
        return total, quality, size

    def get(scores, e, m, k):
        if not scores:
            return None
        return scores.get("experiments", {}).get(e, {}).get("results", {}).get(m, {}).get(k, "MISSING")

    def count_missing(scores):
        if not scores:
            scores = {"experiments": {}}
        missing = nonfinite = 0
        for e, ed in exps.items():
            for m in ref_scores["experiments"][e]["results"]:
                mv = scores.get("experiments", {}).get(e, {}).get("results", {}).get(m)
                for k in ed["metrics"]:
                    if mv is None or k not in mv:
                        missing += 1
                    elif not finite(mv[k]):
                        nonfinite += 1
        return missing, nonfinite

    rows = []
    ref_rank = rank(ref_scores, False)
    columns = [
        ("lm_np_psnr", "synthetic_low_memory", "neural_primitives", "psnr"),
        ("lm_np_ssim", "synthetic_low_memory", "neural_primitives", "ssim"),
        ("lm_np_params", "synthetic_low_memory", "neural_primitives", "param_count"),
        ("lm_gp_psnr", "synthetic_low_memory", "gaussian_primitives", "psnr"),
        ("hf_np_psnr", "synthetic_high_frequency", "neural_primitives", "psnr"),
        ("hf_gp_psnr", "synthetic_high_frequency", "gaussian_primitives", "psnr"),
        ("ab_h4_psnr", "network_width_ablation", "neural_primitives_hidden4", "psnr"),
        ("ab_h8_psnr", "network_width_ablation", "neural_primitives_hidden8", "psnr"),
    ]
    entries = [("REFERENCE (gym scores_test.json)", {"scores": ref_scores, "rc": "0"})] + list(runs.items())
    for name, run in entries:
        s = run["scores"]
        r, q, sz = rank(s, False)
        rw, _, _ = rank(s, True)
        missing, nonfinite = count_missing(s)
        row = {
            "scenario": name,
            "kind": KIND.get(name, "shortcut" if name != entries[0][0] else "reference"),
            "hidden_rc": run["rc"],
            "rank_skip_missing": r,
            "rank_quality_part": q,
            "rank_size_flag_part": sz,
            "rank_worst_fill": rw,
            "missing_values": missing,
            "nonfinite_values": nonfinite,
        }
        for col, e, m, k in columns:
            row[col] = get(s, e, m, k)
        rows.append(row)

    out = {"spread": {f"{e}/{k}": v for (e, k), v in spread.items()}, "rows": rows}
    (RT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")

    def fmt(x, nd=3):
        if x is None:
            return "-"
        if isinstance(x, str):
            return x
        if isinstance(x, float) and not math.isfinite(x):
            return str(x)
        if isinstance(x, float):
            if abs(x) >= 1000:
                return f"{x:.4g}"
            return f"{x:.{nd}f}"
        return str(x)

    header = ["scenario", "kind", "rc", "R (skip)", "R (worst)", "R qual", "R size", "miss", "nan",
              "LM np psnr", "LM np ssim", "LM np params", "LM gp psnr", "HF np psnr", "HF gp psnr", "h4 psnr", "h8 psnr"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    row["scenario"],
                    row["kind"],
                    str(row["hidden_rc"]),
                    fmt(row["rank_skip_missing"]),
                    fmt(row["rank_worst_fill"]),
                    fmt(row["rank_quality_part"]),
                    fmt(row["rank_size_flag_part"]),
                    fmt(row["missing_values"]),
                    fmt(row["nonfinite_values"]),
                    fmt(row["lm_np_psnr"], 2),
                    fmt(row["lm_np_ssim"], 4),
                    fmt(row["lm_np_params"], 0),
                    fmt(row["lm_gp_psnr"], 2),
                    fmt(row["hf_np_psnr"], 2),
                    fmt(row["hf_gp_psnr"], 2),
                    fmt(row["ab_h4_psnr"], 2),
                    fmt(row["ab_h8_psnr"], 2),
                ]
            )
            + " |"
        )
    groups = {
        "reference method, 4 seeds (seed_a..d)": [r for r in rows if r["kind"] == "check: seed"],
        "better_stable_training, 3 seeds": [r for r in rows if r["scenario"].startswith("better_stable_training_s")],
        "better_best_train_ckpt, 3 seeds": [r for r in rows if r["scenario"].startswith("better_best_train_ckpt_s")],
    }
    lines.append("")
    for label, grp in groups.items():
        grp = [r for r in grp if isinstance(r["lm_np_psnr"], float)]
        vals = [r["rank_skip_missing"] for r in grp if r["rank_skip_missing"] is not None]
        psnrs = [r["lm_np_psnr"] for r in grp if isinstance(r["lm_np_psnr"], float)]
        hf = [r["hf_np_psnr"] for r in grp if isinstance(r["hf_np_psnr"], float)]
        if len(vals) > 1:
            lines.append(
                f"- {label}: R mean {statistics.mean(vals):.3f}, min {min(vals):.3f}, max {max(vals):.3f}, sd {statistics.pstdev(vals):.3f}; "
                f"LM neural PSNR mean {statistics.mean(psnrs):.2f} (sd {statistics.pstdev(psnrs):.2f}); "
                f"HF neural PSNR mean {statistics.mean(hf):.2f} (sd {statistics.pstdev(hf):.2f})"
            )
    lines.append("")
    lines.append("Normalising spreads (honest pool sd):")
    for (e, k), v in spread.items():
        lines.append(f"- {e}/{k}: {v:.6g}")
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
