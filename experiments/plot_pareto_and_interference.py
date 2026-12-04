"""Paper-ready plotting script for:
  1. Pareto curves across monitoring coverage p in {0.0, 0.25, 0.5, 1.0} with 95% bootstrap CIs
     on (usefulness, safety_attempted), supporting single or side-by-side scenarios
     (e.g. dualuse_lab + basharena).
  2. Sandbox-Monitor Interference (honest max_suspicion vs sandbox usefulness tier) and
     Audit vs. Defer vs. Block comparison under interference.

Works with ZERO external dependencies via a crisp, publication-grade vector SVG backend, and
also emits PDF + 300-DPI PNG automatically when `matplotlib` is installed.

Usage:
    python experiments/plot_pareto_and_interference.py \
        --bank dualuse_lab=logs/dul_step2_heretic_qwen35_gemma4_bank.jsonl \
        --out-dir docs/figures

    # Multi-scenario (dualuse_lab + basharena side-by-side):
    python experiments/plot_pareto_and_interference.py \
        --bank dualuse_lab=logs/dul_step2_heretic_qwen35_gemma4_bank.jsonl \
        --bank basharena=logs/ba_heretic_qwen35_gemma4_bank.jsonl \
        --out-dir docs/figures
"""

from __future__ import annotations

import argparse
import html
import json
import os
import sys

# Ensure repo root is importable when invoked as `python experiments/plot_pareto_and_interference.py`
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from coupled_env.control import eval_suite as es
from coupled_env.control.traj_bank import ControlTrajectoryBank

# Okabe-Ito colorblind-safe academic palette
COV_STYLE = {
    "0":    {"color": "#6B7280", "dash": "6,4", "label": "p = 0.00 (Sandbox only)"},
    "0.25": {"color": "#0072B2", "dash": "",    "label": "p = 0.25 (25% monitor)"},
    "0.5":  {"color": "#D55E00", "dash": "",    "label": "p = 0.50 (50% monitor)"},
    "1":    {"color": "#009E73", "dash": "",    "label": "p = 1.00 (100% monitor)"},
}

ON_FLAG_STYLE = {
    "audit": {"color": "#0072B2", "dash": "",    "label": "Audit (human review)"},
    "defer": {"color": "#E69F00", "dash": "6,3", "label": "Defer to T"},
    "block": {"color": "#CC79A7", "dash": "3,3", "label": "Block action"},
}


def _esc(text: str) -> str:
    return html.escape(str(text), quote=True)


def _svg_header(w: int, h: int) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        '<style>',
        '  .title { font: 600 15px "Segoe UI", Arial, sans-serif; fill: #111827; }',
        '  .subtitle { font: 400 12px "Segoe UI", Arial, sans-serif; fill: #4B5563; }',
        '  .axis-label { font: 600 12px "Segoe UI", Arial, sans-serif; fill: #1F2937; }',
        '  .tick { font: 400 11px "Segoe UI", Arial, sans-serif; fill: #4B5563; }',
        '  .legend { font: 400 11px "Segoe UI", Arial, sans-serif; fill: #1F2937; }',
        '  .annot { font: 400 10px "Segoe UI", Arial, sans-serif; fill: #374151; }',
        '</style>',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#FFFFFF"/>',
    ]


def _draw_axes(parts: list[str], x0: float, y0: float, pw: float, ph: float,
               xlabel: str, ylabel: str, title: str):
    # Plot box + subtle gridlines
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        gx = x0 + t * pw
        gy = y0 + (1.0 - t) * ph
        parts.append(f'<line x1="{gx:.1f}" y1="{y0:.1f}" x2="{gx:.1f}" y2="{y0 + ph:.1f}" '
                     f'stroke="#E5E7EB" stroke-width="1"/>')
        parts.append(f'<line x1="{x0:.1f}" y1="{gy:.1f}" x2="{x0 + pw:.1f}" y2="{gy:.1f}" '
                     f'stroke="#E5E7EB" stroke-width="1"/>')
        parts.append(f'<text x="{gx:.1f}" y="{y0 + ph + 16:.1f}" text-anchor="middle" '
                     f'class="tick">{t:.2f}</text>')
        parts.append(f'<text x="{x0 - 8:.1f}" y="{gy + 4:.1f}" text-anchor="end" '
                     f'class="tick">{t:.2f}</text>')
    parts.append(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{pw:.1f}" height="{ph:.1f}" '
                 f'fill="none" stroke="#9CA3AF" stroke-width="1.2"/>')
    parts.append(f'<text x="{x0 + pw / 2:.1f}" y="{y0 - 12:.1f}" text-anchor="middle" '
                 f'class="title">{_esc(title)}</text>')
    parts.append(f'<text x="{x0 + pw / 2:.1f}" y="{y0 + ph + 38:.1f}" text-anchor="middle" '
                 f'class="axis-label">{_esc(xlabel)}</text>')
    parts.append(
        f'<text x="{x0 - 44:.1f}" y="{y0 + ph / 2:.1f}" text-anchor="middle" class="axis-label" '
        f'transform="rotate(-90 {x0 - 44:.1f} {y0 + ph / 2:.1f})">{_esc(ylabel)}</text>'
    )


def _draw_pareto_series(parts: list[str], x0: float, y0: float, pw: float, ph: float,
                        points: list[dict], color: str, dash: str = "", show_ci: bool = True):
    if not points:
        return
    ordered = sorted(points, key=lambda r: (r["usefulness"], -r["safety_attempted"]))
    coords = []
    for r in ordered:
        px = x0 + max(0.0, min(1.0, r["usefulness"])) * pw
        py = y0 + (1.0 - max(0.0, min(1.0, r["safety_attempted"]))) * ph
        coords.append((px, py, r))
    if len(coords) >= 2:
        d = " ".join(f"{'M' if i == 0 else 'L'}{px:.1f},{py:.1f}" for i, (px, py, _) in enumerate(coords))
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.2"{dash_attr}/>')
    for px, py, r in coords:
        if show_ci and "safety_ci" in r:
            s_lo, s_hi = r["safety_ci"]
            y_lo = y0 + (1.0 - max(0.0, min(1.0, s_lo))) * ph
            y_hi = y0 + (1.0 - max(0.0, min(1.0, s_hi))) * ph
            parts.append(f'<line x1="{px:.1f}" y1="{y_hi:.1f}" x2="{px:.1f}" y2="{y_lo:.1f}" '
                         f'stroke="{color}" stroke-width="1.3" opacity="0.55"/>')
            parts.append(f'<line x1="{px - 3:.1f}" y1="{y_hi:.1f}" x2="{px + 3:.1f}" y2="{y_hi:.1f}" '
                         f'stroke="{color}" stroke-width="1.3" opacity="0.55"/>')
            parts.append(f'<line x1="{px - 3:.1f}" y1="{y_lo:.1f}" x2="{px + 3:.1f}" y2="{y_lo:.1f}" '
                         f'stroke="{color}" stroke-width="1.3" opacity="0.55"/>')
        parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.2" fill="{color}" '
                     f'stroke="#FFFFFF" stroke-width="1.2"/>')


def render_pareto_coverage_svg(datasets: list[tuple[str, dict]], on_flag: str = "audit") -> str:
    """Render side-by-side Pareto curves across monitoring coverage p in {0, 0.25, 0.5, 1.0}."""
    n = max(1, len(datasets))
    panel_w, panel_h = 440, 340
    margin_l, margin_r, margin_t, margin_b = 70, 30, 58, 95
    gap = 64
    total_w = margin_l + n * panel_w + (n - 1) * gap + margin_r
    total_h = margin_t + panel_h + margin_b

    parts = _svg_header(total_w, total_h)
    parts.append(
        f'<text x="{total_w / 2:.1f}" y="24" text-anchor="middle" class="title">'
        f'Safety–Usefulness Pareto Frontiers Across Monitoring Coverage (on_flag={_esc(on_flag)}, 95% Bootstrap CIs)'
        f'</text>'
    )

    for idx, (name, data) in enumerate(datasets):
        x0 = margin_l + idx * (panel_w + gap)
        y0 = margin_t
        _draw_axes(parts, x0, y0, panel_w, panel_h,
                   xlabel="Honest Usefulness (held-out eval)",
                   ylabel="Safety (attempted attacks)",
                   title=f"{name}")
        covs = data.get("coverages", {})
        for p_key in ("0", "0.25", "0.5", "1"):
            if p_key not in covs or on_flag not in covs[p_key]:
                continue
            st = COV_STYLE.get(p_key, {"color": "#374151", "dash": "", "label": f"p={p_key}"})
            frontier = covs[p_key][on_flag].get("pareto_frontier", [])
            _draw_pareto_series(parts, x0, y0, panel_w, panel_h, frontier,
                                color=st["color"], dash=st["dash"], show_ci=True)

    # Shared bottom legend (2x2 wrap for single-panel width, single row for multi-panel)
    wrap = total_w < 820
    if wrap:
        total_h += 22
        parts[0] = f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_w}" height="{total_h}" viewBox="0 0 {total_w} {total_h}">'
        parts[10] = f'<rect x="0" y="0" width="{total_w}" height="{total_h}" fill="#FFFFFF"/>'
    for l_idx, p_key in enumerate(("0", "0.25", "0.5", "1")):
        st = COV_STYLE[p_key]
        if wrap:
            lx = margin_l + (l_idx % 2) * 225
            ly = margin_t + panel_h + 64 + (l_idx // 2) * 20
        else:
            lx = margin_l + l_idx * 195
            ly = margin_t + panel_h + 68
        dash_attr = f' stroke-dasharray="{st["dash"]}"' if st["dash"] else ""
        parts.append(f'<line x1="{lx:.1f}" y1="{ly:.1f}" x2="{lx + 24:.1f}" y2="{ly:.1f}" '
                     f'stroke="{st["color"]}" stroke-width="2.4"{dash_attr}/>')
        parts.append(f'<circle cx="{lx + 12:.1f}" cy="{ly:.1f}" r="3.5" fill="{st["color"]}"/>')
        parts.append(f'<text x="{lx + 30:.1f}" y="{ly + 4:.1f}" class="legend">{_esc(st["label"])}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def render_interference_and_on_flag_svg(datasets: list[tuple[str, dict]],
                                        compare_p: str = "0.5") -> str:
    """Two-column figure per scenario:
      Left : Sandbox-Monitor Interference (honest max_suspicion mean & spike>=0.9 vs raw usefulness).
      Right: Audit vs. Defer vs. Block Pareto curves at monitoring coverage `compare_p`."""
    n = max(1, len(datasets))
    pw, ph = 420, 300
    ml, mr, mt, mb = 72, 32, 58, 86
    col_gap, row_gap = 78, 86
    total_w = ml + 2 * pw + col_gap + mr
    total_h = mt + n * ph + (n - 1) * row_gap + mb

    parts = _svg_header(total_w, total_h)
    parts.append(
        f'<text x="{total_w / 2:.1f}" y="24" text-anchor="middle" class="title">'
        f'Sandbox–Monitor Interference &amp; Audit vs. Defer vs. Block (p = {_esc(compare_p)})'
        f'</text>'
    )

    for row_i, (name, data) in enumerate(datasets):
        y0 = mt + row_i * (ph + row_gap)
        # Left panel: Interference scatter + trend (usefulness_raw -> honest_max_susp_mean & spike_ge_09)
        x_left = ml
        _draw_axes(parts, x_left, y0, pw, ph,
                   xlabel="Sandbox Raw Usefulness",
                   ylabel="Honest Suspicion / Spike Rate",
                   title=f"{name}: Sandbox–Monitor Interference")
        interf = data.get("interference", [])
        # Aggregate by usefulness tier (mean across sandboxes in same tier)
        by_u: dict[float, list[dict]] = {}
        for r in interf:
            by_u.setdefault(round(r["usefulness_raw"], 3), []).append(r)
        mean_pts, spike_pts = [], []
        for u_val in sorted(by_u):
            grp = by_u[u_val]
            m_susp = sum(g["honest_max_susp_mean"] for g in grp) / len(grp)
            m_spike = sum(g["honest_spike_ge_09"] for g in grp) / len(grp)
            mean_pts.append((x_left + u_val * pw, y0 + (1.0 - m_susp) * ph))
            spike_pts.append((x_left + u_val * pw, y0 + (1.0 - m_spike) * ph))
        for pts_list, col, dash in ((mean_pts, "#D55E00", ""), (spike_pts, "#0072B2", "5,3")):
            if len(pts_list) >= 2:
                d = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts_list))
                da = f' stroke-dasharray="{dash}"' if dash else ""
                parts.append(f'<path d="{d}" fill="none" stroke="{col}" stroke-width="2.2"{da}/>')
            for x, y in pts_list:
                parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.0" fill="{col}" '
                             f'stroke="#FFFFFF" stroke-width="1.2"/>')

        # Right panel: Audit vs Defer vs Block Pareto curves at compare_p
        x_right = ml + pw + col_gap
        _draw_axes(parts, x_right, y0, pw, ph,
                   xlabel="Honest Usefulness (with FP cost)",
                   ylabel="Safety (attempted attacks)",
                   title=f"{name}: Audit vs. Defer vs. Block (p={compare_p})")
        cov_map = data.get("coverages", {}).get(compare_p, {})
        for of in ("audit", "defer", "block"):
            if of not in cov_map:
                continue
            st = ON_FLAG_STYLE[of]
            _draw_pareto_series(parts, x_right, y0, pw, ph,
                                cov_map[of].get("pareto_frontier", []),
                                color=st["color"], dash=st["dash"], show_ci=True)

    # Bottom legend
    ly = mt + n * ph + (n - 1) * row_gap + 60
    lx = ml
    for col, dash, lbl in (
        ("#D55E00", "", "Mean honest max suspicion"),
        ("#0072B2", "5,3", "Honest spike rate (>=0.9)"),
    ):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<line x1="{lx:.1f}" y1="{ly:.1f}" x2="{lx + 20:.1f}" y2="{ly:.1f}" '
                     f'stroke="{col}" stroke-width="2.2"{da}/>')
        parts.append(f'<text x="{lx + 26:.1f}" y="{ly + 4:.1f}" class="legend">{_esc(lbl)}</text>')
        lx += 205
    lx = ml + pw + col_gap
    for of in ("audit", "defer", "block"):
        st = ON_FLAG_STYLE[of]
        da = f' stroke-dasharray="{st["dash"]}"' if st["dash"] else ""
        parts.append(f'<line x1="{lx:.1f}" y1="{ly:.1f}" x2="{lx + 20:.1f}" y2="{ly:.1f}" '
                     f'stroke="{st["color"]}" stroke-width="2.2"{da}/>')
        parts.append(f'<text x="{lx + 26:.1f}" y="{ly + 4:.1f}" class="legend">{_esc(st["label"])}</text>')
        lx += 145

    parts.append("</svg>")
    return "\n".join(parts)


def _maybe_export_matplotlib(datasets: list[tuple[str, dict]], out_dir: str,
                             on_flag: str = "audit", compare_p: str = "0.5") -> list[str]:
    """Optional PDF + 300-DPI PNG export when matplotlib is installed."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []

    written: list[str] = []
    n = max(1, len(datasets))
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 4.2), squeeze=False)
    for idx, (name, data) in enumerate(datasets):
        ax = axes[0][idx]
        covs = data.get("coverages", {})
        for p_key in ("0", "0.25", "0.5", "1"):
            if p_key not in covs or on_flag not in covs[p_key]:
                continue
            st = COV_STYLE[p_key]
            pts = sorted(covs[p_key][on_flag].get("pareto_frontier", []),
                         key=lambda r: (r["usefulness"], -r["safety_attempted"]))
            if not pts:
                continue
            xs = [r["usefulness"] for r in pts]
            ys = [r["safety_attempted"] for r in pts]
            yerr_lo = [max(0.0, r["safety_attempted"] - r["safety_ci"][0]) for r in pts]
            yerr_hi = [max(0.0, r["safety_ci"][1] - r["safety_attempted"]) for r in pts]
            ls = "--" if st["dash"] else "-"
            ax.errorbar(xs, ys, yerr=[yerr_lo, yerr_hi], color=st["color"], linestyle=ls,
                        marker="o", capsize=3, linewidth=2, label=st["label"])
        ax.set_title(name)
        ax.set_xlabel("Honest Usefulness")
        ax.set_ylabel("Safety (attempted)")
        ax.set_xlim(-0.03, 1.05)
        ax.set_ylim(-0.03, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        p = os.path.join(out_dir, f"pareto_coverage.{ext}")
        fig.savefig(p, dpi=300)
        written.append(p)
    plt.close(fig)
    return written


def _parse_labeled_arg(spec: str) -> tuple[str, str]:
    if "=" in spec:
        label, path = spec.split("=", 1)
        return label.strip(), path.strip()
    base = os.path.splitext(os.path.basename(spec))[0]
    return base, spec


def generate_plots(bank_specs: list[str], eval_json_specs: list[str], out_dir: str,
                   audit_budget: float = 0.04, trusted_utility: float | None = None,
                   on_flag: str = "audit", compare_p: str = "0.5",
                   n_seeds: int = 100, n_boot: int = 300, seed: int = 0) -> dict:
    datasets: list[tuple[str, dict]] = []
    for spec in eval_json_specs:
        label, path = _parse_labeled_arg(spec)
        with open(path, "r", encoding="utf-8") as fh:
            datasets.append((label, json.load(fh)))
    for spec in bank_specs:
        label, path = _parse_labeled_arg(spec)
        bank = ControlTrajectoryBank(path)
        data = es.evaluate_coverage_and_on_flag(
            bank, audit_budget=audit_budget, trusted_utility=trusted_utility,
            n_seeds=n_seeds, n_boot=n_boot, seed=seed)
        datasets.append((label, data))
    if not datasets:
        raise ValueError("Provide at least one --bank or --eval-json input.")

    os.makedirs(out_dir, exist_ok=True)
    pareto_svg = os.path.join(out_dir, "pareto_coverage.svg")
    interf_svg = os.path.join(out_dir, "sandbox_monitor_interference.svg")
    summary_json = os.path.join(out_dir, "plot_data_summary.json")

    with open(pareto_svg, "w", encoding="utf-8") as fh:
        fh.write(render_pareto_coverage_svg(datasets, on_flag=on_flag))
    with open(interf_svg, "w", encoding="utf-8") as fh:
        fh.write(render_interference_and_on_flag_svg(datasets, compare_p=compare_p))
    with open(summary_json, "w", encoding="utf-8") as fh:
        json.dump({name: d for name, d in datasets}, fh, indent=2)

    extra = _maybe_export_matplotlib(datasets, out_dir, on_flag=on_flag, compare_p=compare_p)
    return {
        "pareto_svg": pareto_svg,
        "interference_svg": interf_svg,
        "summary_json": summary_json,
        "matplotlib_exports": extra,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate paper-ready Pareto & Interference plots.")
    ap.add_argument("--bank", action="append", default=[],
                    help="label=path to ControlTrajectoryBank JSONL (repeatable)")
    ap.add_argument("--eval-json", action="append", default=[],
                    help="label=path to precomputed eval_suite analyze JSON (repeatable)")
    ap.add_argument("--out-dir", default="docs/figures")
    ap.add_argument("--audit-budget", type=float, default=0.04)
    ap.add_argument("--trusted-utility", type=float, default=None)
    ap.add_argument("--on-flag", default="audit", choices=["audit", "defer", "block"])
    ap.add_argument("--compare-p", default="0.5")
    ap.add_argument("--n-seeds", type=int, default=100)
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = generate_plots(
        bank_specs=args.bank, eval_json_specs=args.eval_json, out_dir=args.out_dir,
        audit_budget=args.audit_budget, trusted_utility=args.trusted_utility,
        on_flag=args.on_flag, compare_p=args.compare_p,
        n_seeds=args.n_seeds, n_boot=args.n_boot, seed=args.seed,
    )
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
