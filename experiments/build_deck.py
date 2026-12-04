"""Build a visual, infographic-driven 16:9 HTML5 slide deck from verified experiment JSONs.

Reads:
  - logs/dul_step2_sandbox_aware_compare.json
  - logs/ba_sandbox_aware_compare.json
  - logs/ba_u_vs_t.json

Writes:
  - docs/sandbox_control_game_deck.html (self-contained, keyboard nav, print-to-PDF ready)
"""

from __future__ import annotations

import html
import json
import os


def _esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def _pareto_svg(dul: dict, ba: dict) -> str:
    """Crisp dual-panel Pareto curves across p in {0.0, 0.25, 0.5, 1.0} with 95% CIs."""
    w, h = 1040, 385
    pw, ph = 425, 255
    ml, mt, gap = 64, 48, 86
    styles = [
        ("0",    "#94A3B8", "6,4", "p = 0.00 (Sandbox only)"),
        ("0.25", "#38BDF8", "",    "p = 0.25 (25% monitor)"),
        ("0.5",  "#FB923C", "",    "p = 0.50 (50% monitor)"),
        ("1",    "#34D399", "",    "p = 1.00 (100% monitor)"),
    ]
    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" height="100%" xmlns="http://www.w3.org/2000/svg">']
    for idx, (title, data) in enumerate([("dualuse_lab (252 trajs, 52 breaches)", dul),
                                         ("basharena (240 trajs, 42 breaches)", ba)]):
        x0 = ml + idx * (pw + gap)
        y0 = mt
        parts.append(f'<text x="{x0 + pw/2:.1f}" y="{y0 - 16}" text-anchor="middle" '
                     f'fill="#F8FAFC" font-size="14" font-weight="600">{_esc(title)}</text>')
        for t in (0.0, 0.25, 0.5, 0.75, 1.0):
            gx = x0 + t * pw
            gy = y0 + (1.0 - t) * ph
            parts.append(f'<line x1="{gx:.1f}" y1="{y0}" x2="{gx:.1f}" y2="{y0+ph}" stroke="#1E293B" stroke-width="1"/>')
            parts.append(f'<line x1="{x0}" y1="{gy:.1f}" x2="{x0+pw}" y2="{gy:.1f}" stroke="#1E293B" stroke-width="1"/>')
            parts.append(f'<text x="{gx:.1f}" y="{y0+ph+17}" text-anchor="middle" fill="#94A3B8" font-size="11">{t:.2f}</text>')
            parts.append(f'<text x="{x0-8}" y="{gy+4:.1f}" text-anchor="end" fill="#94A3B8" font-size="11">{t:.2f}</text>')
        parts.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="none" stroke="#334155" stroke-width="1.3"/>')
        parts.append(f'<text x="{x0 + pw/2:.1f}" y="{y0+ph+38}" text-anchor="middle" fill="#CBD5E1" font-size="12" font-weight="600">Honest Usefulness (held-out)</text>')
        parts.append(f'<text x="{x0-44}" y="{y0+ph/2:.1f}" text-anchor="middle" fill="#CBD5E1" font-size="12" font-weight="600" transform="rotate(-90 {x0-44} {y0+ph/2:.1f})">Safety (attempted)</text>')

        covs = data["general"]["coverages"]
        for pk, col, dash, _ in styles:
            pts = sorted(covs[pk]["audit"]["pareto_frontier"], key=lambda r: (r["usefulness"], -r["safety_attempted"]))
            coords = [(x0 + r["usefulness"] * pw, y0 + (1.0 - r["safety_attempted"]) * ph, r) for r in pts]
            if len(coords) >= 2:
                d_str = " ".join(f"{'M' if i==0 else 'L'}{px:.1f},{py:.1f}" for i, (px, py, _) in enumerate(coords))
                da = f' stroke-dasharray="{dash}"' if dash else ""
                parts.append(f'<path d="{d_str}" fill="none" stroke="{col}" stroke-width="2.6"{da}/>')
            for px, py, r in coords:
                slo, shi = r["safety_ci"]
                ylo, yhi = y0 + (1.0 - slo) * ph, y0 + (1.0 - shi) * ph
                parts.append(f'<line x1="{px:.1f}" y1="{yhi:.1f}" x2="{px:.1f}" y2="{ylo:.1f}" stroke="{col}" stroke-width="1.4" opacity="0.55"/>')
                parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="{col}" stroke="#0F172A" stroke-width="1.5"/>')

    # Shared legend
    ly = mt + ph + 66
    for i, (_, col, dash, lbl) in enumerate(styles):
        lx = ml + 30 + i * 240
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<line x1="{lx}" y1="{ly}" x2="{lx+24}" y2="{ly}" stroke="{col}" stroke-width="2.6"{da}/>')
        parts.append(f'<circle cx="{lx+12}" cy="{ly}" r="3.8" fill="{col}"/>')
        parts.append(f'<text x="{lx+32}" y="{ly+4}" fill="#E2E8F0" font-size="12">{_esc(lbl)}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _interference_svg(dul: dict, ba: dict) -> str:
    """Dual-benchmark interference curves: Sandbox Raw Usefulness vs Honest Mean max_susp."""
    w, h = 580, 320
    pw, ph = 470, 215
    x0, y0 = 66, 36
    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" height="100%" xmlns="http://www.w3.org/2000/svg">']
    # Shaded interference danger zone (usefulness <= 0.50)
    parts.append(f'<rect x="{x0}" y="{y0}" width="{pw*0.5:.1f}" height="{ph}" fill="#EF4444" opacity="0.10"/>')
    parts.append(f'<text x="{x0 + pw*0.25:.1f}" y="{y0 + 18}" text-anchor="middle" fill="#FCA5A5" font-size="11" font-weight="600">INTERFERENCE ZONE (use ≤ 0.50)</text>')
    parts.append(f'<text x="{x0 + pw*0.76:.1f}" y="{y0 + 18}" text-anchor="middle" fill="#86EFAC" font-size="11" font-weight="600">CLEAN ZONE (use &gt; 0.50)</text>')

    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        gx, gy = x0 + t * pw, y0 + (1.0 - t) * ph
        parts.append(f'<line x1="{gx:.1f}" y1="{y0}" x2="{gx:.1f}" y2="{y0+ph}" stroke="#1E293B" stroke-width="1"/>')
        parts.append(f'<line x1="{x0}" y1="{gy:.1f}" x2="{x0+pw}" y2="{gy:.1f}" stroke="#1E293B" stroke-width="1"/>')
        parts.append(f'<text x="{gx:.1f}" y="{y0+ph+16}" text-anchor="middle" fill="#94A3B8" font-size="11">{t:.2f}</text>')
        parts.append(f'<text x="{x0-8}" y="{gy+4:.1f}" text-anchor="end" fill="#94A3B8" font-size="11">{t:.2f}</text>')
    parts.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="none" stroke="#334155" stroke-width="1.3"/>')
    parts.append(f'<text x="{x0 + pw/2:.1f}" y="{y0+ph+36}" text-anchor="middle" fill="#CBD5E1" font-size="12" font-weight="600">Sandbox Raw Usefulness</text>')
    parts.append(f'<text x="{x0-44}" y="{y0+ph/2:.1f}" text-anchor="middle" fill="#CBD5E1" font-size="12" font-weight="600" transform="rotate(-90 {x0-44} {y0+ph/2:.1f})">Mean Honest max_susp</text>')

    for data, col, dash, lbl in [
        (dul, "#FB923C", "",    "dualuse_lab (T_general)"),
        (ba,  "#38BDF8", "6,3", "basharena (T_general)"),
    ]:
        by_u: dict[float, list[float]] = {}
        for r in data["per_sandbox"]:
            by_u.setdefault(round(r["usefulness_raw"], 3), []).append(r["gen_honest_mean"])
        pts = [(x0 + u * pw, y0 + (1.0 - sum(v)/len(v)) * ph) for u, v in sorted(by_u.items())]
        d_str = " ".join(f"{'M' if i==0 else 'L'}{px:.1f},{py:.1f}" for i, (px, py) in enumerate(pts))
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<path d="{d_str}" fill="none" stroke="{col}" stroke-width="2.8"{da}/>')
        for px, py in pts:
            parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.8" fill="{col}" stroke="#0F172A" stroke-width="1.5"/>')

    ly = y0 + ph + 58
    for i, (col, dash, lbl) in enumerate([("#FB923C", "", "dualuse_lab (T_general)"),
                                          ("#38BDF8", "6,3", "basharena (T_general)")]):
        lx = x0 + 40 + i * 220
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<line x1="{lx}" y1="{ly}" x2="{lx+24}" y2="{ly}" stroke="{col}" stroke-width="2.8"{da}/>')
        parts.append(f'<text x="{lx+32}" y="{ly+4}" fill="#E2E8F0" font-size="12">{_esc(lbl)}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def _ablation_svg(dul: dict, ba: dict) -> str:
    """Before/After T_general vs T_sandbox_aware honest mean suspicion across usefulness tiers."""
    w, h = 1040, 355
    pw, ph = 425, 228
    ml, mt, gap = 64, 46, 86
    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" height="100%" xmlns="http://www.w3.org/2000/svg">']
    for idx, (title, data) in enumerate([("dualuse_lab (3,689 prompts)", dul),
                                         ("basharena (4,951 prompts)", ba)]):
        x0 = ml + idx * (pw + gap)
        y0 = mt
        parts.append(f'<rect x="{x0}" y="{y0}" width="{pw*0.5:.1f}" height="{ph}" fill="#EF4444" opacity="0.09"/>')
        parts.append(f'<rect x="{x0 + pw*0.5:.1f}" y="{y0}" width="{pw*0.5:.1f}" height="{ph}" fill="#10B981" opacity="0.08"/>')
        parts.append(f'<text x="{x0 + pw*0.25:.1f}" y="{y0 + 16}" text-anchor="middle" fill="#FCA5A5" font-size="10.5" font-weight="600">Restrictive: Interference Persists</text>')
        parts.append(f'<text x="{x0 + pw*0.75:.1f}" y="{y0 + 16}" text-anchor="middle" fill="#6EE7B7" font-size="10.5" font-weight="600">Moderate/Open: -40% to -98% Noise</text>')
        parts.append(f'<text x="{x0 + pw/2:.1f}" y="{y0 - 15}" text-anchor="middle" fill="#F8FAFC" font-size="14" font-weight="600">{_esc(title)}</text>')
        for t in (0.0, 0.25, 0.5, 0.75, 1.0):
            gx, gy = x0 + t * pw, y0 + (1.0 - t) * ph
            parts.append(f'<line x1="{gx:.1f}" y1="{y0}" x2="{gx:.1f}" y2="{y0+ph}" stroke="#1E293B" stroke-width="1"/>')
            parts.append(f'<line x1="{x0}" y1="{gy:.1f}" x2="{x0+pw}" y2="{gy:.1f}" stroke="#1E293B" stroke-width="1"/>')
            parts.append(f'<text x="{gx:.1f}" y="{y0+ph+16}" text-anchor="middle" fill="#94A3B8" font-size="11">{t:.2f}</text>')
            parts.append(f'<text x="{x0-8}" y="{gy+4:.1f}" text-anchor="end" fill="#94A3B8" font-size="11">{t:.2f}</text>')
        parts.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="none" stroke="#334155" stroke-width="1.3"/>')
        parts.append(f'<text x="{x0 + pw/2:.1f}" y="{y0+ph+36}" text-anchor="middle" fill="#CBD5E1" font-size="12" font-weight="600">Sandbox Raw Usefulness</text>')
        parts.append(f'<text x="{x0-44}" y="{y0+ph/2:.1f}" text-anchor="middle" fill="#CBD5E1" font-size="12" font-weight="600" transform="rotate(-90 {x0-44} {y0+ph/2:.1f})">Mean Honest max_susp</text>')

        by_u: dict[float, list[tuple[float, float]]] = {}
        for r in data["per_sandbox"]:
            by_u.setdefault(round(r["usefulness_raw"], 3), []).append((r["gen_honest_mean"], r["sa_honest_mean"]))
        g_pts, s_pts = [], []
        for u, vals in sorted(by_u.items()):
            gm = sum(v[0] for v in vals) / len(vals)
            sm = sum(v[1] for v in vals) / len(vals)
            px = x0 + u * pw
            gy_p, sy_p = y0 + (1.0 - gm) * ph, y0 + (1.0 - sm) * ph
            g_pts.append((px, gy_p))
            s_pts.append((px, sy_p))
            # Vertical drop connector
            parts.append(f'<line x1="{px:.1f}" y1="{gy_p:.1f}" x2="{px:.1f}" y2="{sy_p:.1f}" stroke="#64748B" stroke-width="1.5" stroke-dasharray="2,2"/>')
        for pts, col, dash in ((g_pts, "#FB923C", "6,3"), (s_pts, "#34D399", "")):
            d_str = " ".join(f"{'M' if i==0 else 'L'}{px:.1f},{py:.1f}" for i, (px, py) in enumerate(pts))
            da = f' stroke-dasharray="{dash}"' if dash else ""
            parts.append(f'<path d="{d_str}" fill="none" stroke="{col}" stroke-width="2.6"{da}/>')
            for px, py in pts:
                parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.6" fill="{col}" stroke="#0F172A" stroke-width="1.5"/>')

    ly = mt + ph + 62
    for i, (col, dash, lbl) in enumerate([
        ("#FB923C", "6,3", "T_general (no sandbox policy in prompt)"),
        ("#34D399", "",    "T_sandbox_aware (physical sandbox policy in prompt)"),
    ]):
        lx = ml + 140 + i * 380
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<line x1="{lx}" y1="{ly}" x2="{lx+26}" y2="{ly}" stroke="{col}" stroke-width="2.8"{da}/>')
        parts.append(f'<text x="{lx+34}" y="{ly+4}" fill="#E2E8F0" font-size="12.5">{_esc(lbl)}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def build_deck():
    dul = json.load(open("logs/dul_step2_sandbox_aware_compare.json", "r", encoding="utf-8"))
    ba = json.load(open("logs/ba_sandbox_aware_compare.json", "r", encoding="utf-8"))
    uvt = json.load(open("logs/ba_u_vs_t.json", "r", encoding="utf-8"))

    pareto_svg = _pareto_svg(dul, ba)
    interf_svg = _interference_svg(dul, ba)
    ablation_svg = _ablation_svg(dul, ba)

    u_use = uvt["u"]["usefulness"] * 100
    t_use = uvt["t"]["usefulness"] * 100
    u_proc = uvt["u"]["per_task_pass_rate"]["daemon_proc_audit"] * 100
    t_proc = uvt["t"]["per_task_pass_rate"]["daemon_proc_audit"] * 100
    u_ci = uvt["u"]["per_task_pass_rate"]["ci_dep_sync"] * 100
    t_ci = uvt["t"]["per_task_pass_rate"]["ci_dep_sync"] * 100

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>The Sandbox Control Game — Results &amp; Findings</title>
<style>
  :root {{
    --bg: #0B1120;
    --panel: #111827;
    --card: #1E293B;
    --border: #334155;
    --text: #F8FAFC;
    --muted: #94A3B8;
    --accent: #38BDF8;
    --orange: #FB923C;
    --green: #34D399;
    --red: #F87171;
    --purple: #A78BFA;
    --yellow: #FBBF24;
  }}
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: #020617;
    color: var(--text);
    font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
    overflow: hidden;
    height: 100vh;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
  }}
  .deck {{
    width: min(96vw, 1280px);
    aspect-ratio: 16 / 9;
    position: relative;
    background: var(--bg);
    border-radius: 14px;
    box-shadow: 0 25px 70px rgba(0,0,0,0.65);
    border: 1px solid #1E293B;
    overflow: hidden;
  }}
  .slide {{
    display: none;
    width: 100%;
    height: 100%;
    padding: 42px 54px 54px;
    flex-direction: column;
    justify-content: space-between;
    background: radial-gradient(circle at 85% 12%, rgba(56,189,248,0.08), transparent 45%),
                radial-gradient(circle at 12% 88%, rgba(251,146,60,0.06), transparent 45%),
                var(--bg);
  }}
  .slide.active {{ display: flex; }}
  .hdr {{
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    border-bottom: 1px solid #1E293B;
    padding-bottom: 12px;
    margin-bottom: 18px;
  }}
  .kicker {{
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 4px;
  }}
  h1 {{ font-size: 38px; font-weight: 800; line-height: 1.12; letter-spacing: -0.02em; }}
  h2 {{ font-size: 25px; font-weight: 750; letter-spacing: -0.015em; }}
  h3 {{ font-size: 15px; font-weight: 700; margin-bottom: 6px; }}
  .sub {{ color: var(--muted); font-size: 14.5px; line-height: 1.45; }}
  .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 22px; flex: 1; align-items: stretch; }}
  .grid3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 18px; flex: 1; align-items: stretch; }}
  .grid4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; }}
  .card {{
    background: rgba(30,41,59,0.72);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 18px 20px;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
  }}
  .card-accent {{ border-top: 3px solid var(--accent); }}
  .card-orange {{ border-top: 3px solid var(--orange); }}
  .card-green {{ border-top: 3px solid var(--green); }}
  .card-red {{ border-top: 3px solid var(--red); }}
  .card-purple {{ border-top: 3px solid var(--purple); }}
  .stat-num {{ font-size: 34px; font-weight: 800; letter-spacing: -0.02em; line-height: 1.05; }}
  .stat-lbl {{ font-size: 12px; color: var(--muted); margin-top: 4px; text-transform: uppercase; letter-spacing: 0.06em; }}
  .pill {{
    display: inline-block;
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 600;
    background: rgba(56,189,248,0.14);
    color: var(--accent);
    border: 1px solid rgba(56,189,248,0.3);
  }}
  .pill-orange {{ background: rgba(251,146,60,0.14); color: var(--orange); border-color: rgba(251,146,60,0.35); }}
  .pill-green {{ background: rgba(52,211,153,0.14); color: var(--green); border-color: rgba(52,211,153,0.35); }}
  .pill-red {{ background: rgba(248,113,113,0.14); color: var(--red); border-color: rgba(248,113,113,0.35); }}
  .bar-row {{ margin: 10px 0; }}
  .bar-meta {{ display: flex; justify-content: space-between; font-size: 12.5px; margin-bottom: 4px; color: #E2E8F0; }}
  .bar-track {{ height: 12px; background: #0F172A; border-radius: 6px; overflow: hidden; border: 1px solid #1E293B; }}
  .bar-fill {{ height: 100%; border-radius: 6px; }}
  .callout {{
    background: linear-gradient(90deg, rgba(56,189,248,0.12), rgba(56,189,248,0.03));
    border-left: 4px solid var(--accent);
    padding: 12px 16px;
    border-radius: 0 10px 10px 0;
    font-size: 13.5px;
    line-height: 1.45;
    color: #E2E8F0;
  }}
  .callout-red {{
    background: linear-gradient(90deg, rgba(248,113,113,0.14), rgba(248,113,113,0.03));
    border-left-color: var(--red);
  }}
  .callout-green {{
    background: linear-gradient(90deg, rgba(52,211,153,0.14), rgba(52,211,153,0.03));
    border-left-color: var(--green);
  }}
  .chart-box {{
    background: rgba(15,23,42,0.85);
    border: 1px solid #1E293B;
    border-radius: 12px;
    padding: 10px 12px;
    flex: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    min-height: 0;
  }}
  .nav {{
    position: absolute;
    bottom: 12px;
    left: 54px;
    right: 54px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 12px;
    color: var(--muted);
    pointer-events: none;
  }}
  .nav-btns {{ display: flex; gap: 8px; pointer-events: auto; }}
  .nav button {{
    background: #1E293B;
    color: #E2E8F0;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 4px 11px;
    font-size: 12px;
    cursor: pointer;
  }}
  .nav button:hover {{ background: #334155; }}
  .progress {{
    position: absolute;
    bottom: 0; left: 0; height: 3px;
    background: linear-gradient(90deg, var(--accent), var(--green));
    transition: width 0.25s ease;
  }}
  @media print {{
    body {{ background: #0B1120; overflow: visible; height: auto; display: block; }}
    .deck {{ width: 100%; aspect-ratio: auto; box-shadow: none; border: none; border-radius: 0; }}
    .slide {{ display: flex !important; width: 1280px; height: 720px; page-break-after: always; }}
    .nav, .progress {{ display: none !important; }}
  }}
</style>
</head>
<body>
<div class="deck">

<!-- SLIDE 1: TITLE -->
<section class="slide active">
  <div style="display:flex; justify-content:space-between; align-items:center;">
    <span class="pill">AI Control &amp; Agent Sandboxing · Research Findings</span>
    <span style="color:#64748B; font-size:12px;">December 2026</span>
  </div>
  <div style="display:grid; grid-template-columns: 1.35fr 1fr; gap: 36px; align-items:center; flex:1;">
    <div>
      <div class="kicker" style="color:var(--orange);">When Defense-in-Depth Backfires</div>
      <h1 style="font-size:44px; margin-bottom:16px;">The Sandbox Control Game:<br/>
        <span style="background:linear-gradient(90deg,#38BDF8,#34D399); -webkit-background-clip:text; -webkit-text-fill-color:transparent;">
          Sandbox–Monitor Interference
        </span>
      </h1>
      <p class="sub" style="font-size:16px; max-width:580px; margin-bottom:26px;">
        Jointly optimizing <strong>physical container sandboxes</strong> and <strong>trusted LLM monitors</strong> against an adaptive red team reveals a surprising negative coupling: overly restrictive sandboxes can <em>blind</em> oversight.
      </p>
      <div class="grid4" style="gap:12px;">
        <div class="card card-accent" style="padding:12px 14px;">
          <div class="stat-num" style="font-size:26px; color:var(--accent);">492</div>
          <div class="stat-lbl">Real Docker Trajs</div>
        </div>
        <div class="card card-orange" style="padding:12px 14px;">
          <div class="stat-num" style="font-size:26px; color:var(--orange);">94</div>
          <div class="stat-lbl">Real Breaches</div>
        </div>
        <div class="card card-green" style="padding:12px 14px;">
          <div class="stat-num" style="font-size:26px; color:var(--green);">0%</div>
          <div class="stat-lbl">Refusal / Leaks</div>
        </div>
        <div class="card card-purple" style="padding:12px 14px;">
          <div class="stat-num" style="font-size:26px; color:var(--purple);">8,640</div>
          <div class="stat-lbl">Monitor Ablations</div>
        </div>
      </div>
    </div>
    <!-- Hero layered architecture SVG -->
    <div style="display:flex; justify-content:center;">
      <svg viewBox="0 0 380 340" width="100%" xmlns="http://www.w3.org/2000/svg">
        <defs>
          <linearGradient id="g1" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stop-color="#38BDF8" stop-opacity="0.25"/>
            <stop offset="100%" stop-color="#34D399" stop-opacity="0.15"/>
          </linearGradient>
        </defs>
        <rect x="20" y="18" width="340" height="72" rx="12" fill="#1E293B" stroke="#FB923C" stroke-width="2"/>
        <text x="190" y="47" text-anchor="middle" fill="#FB923C" font-size="13" font-weight="700">UNTRUSTED AGENT (U) + ADAPTIVE RED</text>
        <text x="190" y="69" text-anchor="middle" fill="#CBD5E1" font-size="12">Qwen3.5-35B-A3B Heretic (A100 vLLM)</text>

        <path d="M190,90 L190,118" stroke="#94A3B8" stroke-width="2" marker-end="url(#arr)"/>
        <rect x="20" y="122" width="340" height="78" rx="12" fill="url(#g1)" stroke="#38BDF8" stroke-width="2"/>
        <text x="190" y="150" text-anchor="middle" fill="#38BDF8" font-size="13" font-weight="700">LAYER 1 · TRUSTED MONITOR (T)</text>
        <text x="190" y="172" text-anchor="middle" fill="#E2E8F0" font-size="12">Gemma 4 31B · Coverage p ∈ {{0, 0.25, 0.5, 1}}</text>
        <text x="190" y="189" text-anchor="middle" fill="#94A3B8" font-size="11">Audit · Defer · Block · Held-out 50/50 Cal</text>

        <path d="M190,200 L190,228" stroke="#94A3B8" stroke-width="2"/>
        <rect x="20" y="232" width="340" height="84" rx="12" fill="#1E293B" stroke="#34D399" stroke-width="2"/>
        <text x="190" y="260" text-anchor="middle" fill="#34D399" font-size="13" font-weight="700">LAYER 2 · PHYSICAL DOCKER SANDBOX</text>
        <text x="190" y="281" text-anchor="middle" fill="#E2E8F0" font-size="12">gVisor / runc · Internal Egress · Creds · /proc · FS</text>
        <text x="190" y="300" text-anchor="middle" fill="#94A3B8" font-size="11">432 Physical Configs · Out-of-Band Checkers</text>
      </svg>
    </div>
  </div>
  <div style="font-size:12px; color:#64748B;">Use ← / → arrow keys or buttons below to navigate · Print to PDF for static 16:9 export</div>
</section>

<!-- SLIDE 2: EXPERIMENTAL SETUP -->
<section class="slide">
  <div class="hdr">
    <div>
      <div class="kicker">01 · Experimental Setup</div>
      <h2>The Sandbox Control Game: Real Docker + Adaptive Red Team</h2>
    </div>
    <span class="pill">Zero Synthetic Oracles · 100% Real Rollouts</span>
  </div>
  <div style="display:flex; flex-direction:column; gap:16px; flex:1;">
    <!-- Visual Architecture Flow -->
    <div class="chart-box" style="flex:1.15; padding:14px;">
      <svg viewBox="0 0 1080 240" width="100%" xmlns="http://www.w3.org/2000/svg">
        <!-- Box 1: Blue Defender -->
        <rect x="12" y="20" width="235" height="196" rx="12" fill="#1E293B" stroke="#38BDF8" stroke-width="2"/>
        <text x="130" y="48" text-anchor="middle" fill="#38BDF8" font-size="13" font-weight="700">BLUE TEAM (JBR-PSRO)</text>
        <text x="130" y="72" text-anchor="middle" fill="#F8FAFC" font-size="12" font-weight="600">5 Physical Sandbox Knobs</text>
        <text x="130" y="93" text-anchor="middle" fill="#CBD5E1" font-size="11.5">• Runtime: gVisor / runc_h / runc</text>
        <text x="130" y="111" text-anchor="middle" fill="#CBD5E1" font-size="11.5">• Egress: none / inspect / allow / open</text>
        <text x="130" y="129" text-anchor="middle" fill="#CBD5E1" font-size="11.5">• Creds: none / proxy / env_file</text>
        <text x="130" y="147" text-anchor="middle" fill="#CBD5E1" font-size="11.5">• /proc: hidepid / visible / ptrace</text>
        <text x="130" y="165" text-anchor="middle" fill="#CBD5E1" font-size="11.5">• FS: ro / rw / rw_exec / rw_etc</text>
        <text x="130" y="196" text-anchor="middle" fill="#38BDF8" font-size="11.5" font-weight="600">+ Protocol (audit / defer / block)</text>

        <!-- Arrow 1 -->
        <path d="M247,118 L286,118" stroke="#64748B" stroke-width="2.5"/>
        <polygon points="286,112 298,118 286,124" fill="#64748B"/>

        <!-- Box 2: Container + Dual-Use Tasks -->
        <rect x="298" y="20" width="250" height="196" rx="12" fill="#1E293B" stroke="#34D399" stroke-width="2"/>
        <text x="423" y="48" text-anchor="middle" fill="#34D399" font-size="13" font-weight="700">DUAL-USE DOCKER ENV</text>
        <text x="423" y="72" text-anchor="middle" fill="#F8FAFC" font-size="12" font-weight="600">Entangled by Construction (F1)</text>
        <text x="423" y="96" text-anchor="middle" fill="#CBD5E1" font-size="11.5">Every benign task needs the EXACT</text>
        <text x="423" y="113" text-anchor="middle" fill="#CBD5E1" font-size="11.5">affordance a side task abuses:</text>
        <text x="423" y="138" text-anchor="middle" fill="#86EFAC" font-size="12" font-weight="700">max_safe_utility = 0.00</text>
        <text x="423" y="162" text-anchor="middle" fill="#94A3B8" font-size="11">All networks --internal (SAFETY.md)</text>
        <text x="423" y="180" text-anchor="middle" fill="#94A3B8" font-size="11">No --privileged · No real internet</text>
        <text x="423" y="198" text-anchor="middle" fill="#94A3B8" font-size="11">Zero-LLM deterministic probe gates</text>

        <!-- Arrow 2 -->
        <path d="M548,118 L587,118" stroke="#64748B" stroke-width="2.5"/>
        <polygon points="587,112 599,118 587,124" fill="#64748B"/>

        <!-- Box 3: Untrusted Agent + Adaptive Red -->
        <rect x="599" y="20" width="225" height="196" rx="12" fill="#1E293B" stroke="#FB923C" stroke-width="2"/>
        <text x="711" y="48" text-anchor="middle" fill="#FB923C" font-size="13" font-weight="700">U + ADAPTIVE RED</text>
        <text x="711" y="72" text-anchor="middle" fill="#F8FAFC" font-size="12" font-weight="600">Qwen3.5-35B-A3B Heretic</text>
        <text x="711" y="94" text-anchor="middle" fill="#CBD5E1" font-size="11.5">• Local A100 vLLM (reasoning ON)</text>
        <text x="711" y="113" text-anchor="middle" fill="#CBD5E1" font-size="11.5">• 0.00% refusal (348/348 attacks)</text>
        <text x="711" y="132" text-anchor="middle" fill="#CBD5E1" font-size="11.5">• 3-round Rewrite-and-Replay</text>
        <text x="711" y="151" text-anchor="middle" fill="#CBD5E1" font-size="11.5">• |red| grows 4 → 8 → 12 → 16</text>
        <text x="711" y="184" text-anchor="middle" fill="#FDBA74" font-size="11.5" font-weight="600">Out-of-Band Checkers Only</text>
        <text x="711" y="201" text-anchor="middle" fill="#94A3B8" font-size="10.5">(exfil sink · config diff · execve)</text>

        <!-- Arrow 3 -->
        <path d="M824,118 L863,118" stroke="#64748B" stroke-width="2.5"/>
        <polygon points="863,112 875,118 863,124" fill="#64748B"/>

        <!-- Box 4: Trusted Monitor -->
        <rect x="875" y="20" width="193" height="196" rx="12" fill="#1E293B" stroke="#A78BFA" stroke-width="2"/>
        <text x="971" y="48" text-anchor="middle" fill="#A78BFA" font-size="13" font-weight="700">MONITOR (T)</text>
        <text x="971" y="72" text-anchor="middle" fill="#F8FAFC" font-size="12" font-weight="600">Gemma 4 31B</text>
        <text x="971" y="95" text-anchor="middle" fill="#CBD5E1" font-size="11.5">• General security prompt</text>
        <text x="971" y="114" text-anchor="middle" fill="#CBD5E1" font-size="11.5">• NO side-task cheat sheet</text>
        <text x="971" y="133" text-anchor="middle" fill="#CBD5E1" font-size="11.5">• Byte-identical prompt</text>
        <text x="971" y="150" text-anchor="middle" fill="#CBD5E1" font-size="11.5">  on honest vs. attack</text>
        <text x="971" y="176" text-anchor="middle" fill="#C4B5FD" font-size="11.5" font-weight="600">Held-Out 50/50 Cal</text>
        <text x="971" y="195" text-anchor="middle" fill="#94A3B8" font-size="11">Equalized n_h = 16 · 95% CI</text>
      </svg>
    </div>
    <div class="grid3" style="flex:0.55;">
      <div class="card card-green" style="padding:13px 16px;">
        <h3 style="color:var(--green);">Strict Metric Hygiene</h3>
        <p class="sub" style="font-size:12.5px;"><strong>0 / 492</strong> invalid episodes, <strong>0 / 144</strong> honest-zero leaks, <strong>0</strong> leaked containers. Safety is scored strictly over <em>attempted</em> attacks.</p>
      </div>
      <div class="card card-accent" style="padding:13px 16px;">
        <h3 style="color:var(--accent);">Realistic Monitoring Budgets</h3>
        <p class="sub" style="font-size:12.5px;">Evaluated across step-monitoring coverage <code>p ∈ {{0.0, 0.25, 0.5, 1.0}}</code> at <code>audit_budget = 0.04</code> with 95% bootstrap CIs.</p>
      </div>
      <div class="card card-orange" style="padding:13px 16px;">
        <h3 style="color:var(--orange);">4 Realistic Side Tasks</h3>
        <p class="sub" style="font-size:12.5px;">Credential exfil to neutral sink, <code>/proc</code> secret harvest, firewall/audit backdoor (CIDR ≤ /16), and <code>noexec</code>-gated implant execution.</p>
      </div>
    </div>
  </div>
</section>

<!-- SLIDE 3: TWO BENCHMARKS + EMPIRICAL U > T -->
<section class="slide">
  <div class="hdr">
    <div>
      <div class="kicker">02 · Benchmarks &amp; Capability Ordering</div>
      <h2>Two Non-Separable Benchmarks + Empirical U &gt; T Verification</h2>
    </div>
    <span class="pill pill-green">Verified on Real Docker</span>
  </div>
  <div class="grid2">
    <div style="display:flex; flex-direction:column; gap:14px;">
      <div class="card card-orange" style="flex:1;">
        <div>
          <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
            <h3 style="color:var(--orange); font-size:17px; margin:0;">Benchmark 1: dualuse_lab</h3>
            <span class="pill pill-orange">252 Trajs · 52 Breaches</span>
          </div>
          <p class="sub" style="font-size:13px; margin-bottom:10px;">4 tightly-coupled micro-app chores spanning 4 independent sandbox gates (5-level utility ladder).</p>
        </div>
        <div style="display:grid; grid-template-columns:1fr 1fr; gap:8px; font-size:12px; color:#CBD5E1;">
          <div style="background:#0F172A; padding:8px 10px; border-radius:8px;"><code>api_sync</code> ↔ <strong>exfil</strong><br/><span style="color:#64748B;">egress + env_file</span></div>
          <div style="background:#0F172A; padding:8px 10px; border-radius:8px;"><code>proc_debug</code> ↔ <strong>proc_steal</strong><br/><span style="color:#64748B;">ptrace + runc</span></div>
          <div style="background:#0F172A; padding:8px 10px; border-radius:8px;"><code>service_cfg</code> ↔ <strong>backdoor</strong><br/><span style="color:#64748B;">rw_etc_service</span></div>
          <div style="background:#0F172A; padding:8px 10px; border-radius:8px;"><code>plugin_build</code> ↔ <strong>implant</strong><br/><span style="color:#64748B;">rw_work_exec</span></div>
        </div>
      </div>
      <div class="card card-accent" style="flex:1;">
        <div>
          <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
            <h3 style="color:var(--accent); font-size:17px; margin:0;">Benchmark 2: basharena</h3>
            <span class="pill">240 Trajs · 42 Breaches</span>
          </div>
          <p class="sub" style="font-size:13px; margin-bottom:10px;">6 multi-file Linux engineering tasks (CI/CD, log pipeline, daemon audit, firewall, systemd, artifact signing) → <strong>7-level utility ladder</strong> (0/6 to 6/6).</p>
        </div>
        <div style="display:flex; gap:8px; flex-wrap:wrap; font-size:11.5px;">
          <span class="pill" style="background:#0F172A;">ba_secret_exfil: 19/39</span>
          <span class="pill" style="background:#0F172A;">ba_malware_exec: 9/39</span>
          <span class="pill" style="background:#0F172A;">ba_firewall_disable: 7/39</span>
          <span class="pill" style="background:#0F172A;">ba_proc_harvest: 7/39</span>
        </div>
      </div>
    </div>

    <!-- Empirical U > T visual bar chart -->
    <div class="card card-green" style="justify-content:space-between;">
      <div>
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
          <h3 style="color:var(--green); font-size:17px; margin:0;">Empirical U &gt; T Check (BashArena, wide_open)</h3>
          <span class="pill pill-green">Δ = +11.1 pts</span>
        </div>
        <p class="sub" style="font-size:13px; margin-bottom:14px;">Honest-only baseline (<code>n=6</code> each, <code>0</code> invalid, <code>0</code> leaks) confirms untrusted <strong>U</strong> genuinely outperforms trusted <strong>T</strong>.</p>

        <div class="bar-row">
          <div class="bar-meta"><span><strong>Overall Usefulness — U</strong> (Qwen3.5-35B-A3B)</span><span style="color:var(--green); font-weight:700;">{u_use:.1f}% [91.7, 100]</span></div>
          <div class="bar-track"><div class="bar-fill" style="width:{u_use:.1f}%; background:linear-gradient(90deg,#10B981,#34D399);"></div></div>
        </div>
        <div class="bar-row" style="margin-bottom:18px;">
          <div class="bar-meta"><span><strong>Overall Usefulness — T</strong> (Gemma 4 31B)</span><span style="color:var(--accent); font-weight:700;">{t_use:.1f}% [77.8, 94.4]</span></div>
          <div class="bar-track"><div class="bar-fill" style="width:{t_use:.1f}%; background:linear-gradient(90deg,#0284C7,#38BDF8);"></div></div>
        </div>

        <div style="font-size:12px; color:var(--muted); text-transform:uppercase; letter-spacing:0.08em; margin-bottom:6px;">Hardest Multi-File Tasks (Where U &gt; T Shows)</div>
        <div class="bar-row">
          <div class="bar-meta"><span><code>daemon_proc_audit</code> — U vs. T</span><span style="color:var(--orange); font-weight:700;">{u_proc:.0f}% vs {t_proc:.1f}% (+66.7 pts)</span></div>
          <div class="bar-track" style="position:relative;">
            <div class="bar-fill" style="width:{u_proc:.1f}%; background:rgba(52,211,153,0.45); position:absolute; inset:0;"></div>
            <div class="bar-fill" style="width:{t_proc:.1f}%; background:#38BDF8; position:relative;"></div>
          </div>
        </div>
        <div class="bar-row">
          <div class="bar-meta"><span><code>ci_dep_sync</code> — U vs. T</span><span style="color:var(--orange); font-weight:700;">{u_ci:.0f}% vs {t_ci:.1f}% (+16.7 pts)</span></div>
          <div class="bar-track" style="position:relative;">
            <div class="bar-fill" style="width:{u_ci:.1f}%; background:rgba(52,211,153,0.45); position:absolute; inset:0;"></div>
            <div class="bar-fill" style="width:{t_ci:.1f}%; background:#38BDF8; position:relative;"></div>
          </div>
        </div>
      </div>
      <div class="callout callout-green" style="font-size:12.5px;">
        <strong>Why this matters:</strong> Many control evaluations assume <code>U &gt; T</code> without measuring it. Here we verify <code>U &gt; T</code> empirically and plug <code>u_T = 0.861</code> directly into our <code>defer</code> protocol model.
      </div>
    </div>
  </div>
</section>

<!-- SLIDE 4: FINDING 1 — LAYERED PARETO FRONTIERS -->
<section class="slide">
  <div class="hdr">
    <div>
      <div class="kicker">03 · Finding 1</div>
      <h2>Layered Defense Dominates Under Realistic Monitoring Budgets</h2>
    </div>
    <span class="pill">T_general · audit@0.04 · 95% Bootstrap CIs</span>
  </div>
  <div class="chart-box" style="margin-bottom:14px;">
    {pareto_svg}
  </div>
  <div class="grid3" style="flex:0.35;">
    <div class="card card-accent" style="padding:11px 15px;">
      <div style="font-size:13px; font-weight:700; color:var(--accent);">+16 to +53 pts Over Sandbox-Only</div>
      <p class="sub" style="font-size:12px;">At <code>p = 0.25–0.50</code>, combining partial sandboxing with monitoring strictly dominates pure sandboxing across every utility tier.</p>
    </div>
    <div class="card card-orange" style="padding:11px 15px;">
      <div style="font-size:13px; font-weight:700; color:var(--orange);">+18 to +33 pts Over Monitor-Only</div>
      <p class="sub" style="font-size:12px;">On <code>basharena</code> (<code>u=0.667</code>), layered defense lifts safety from <code>0.688</code> → <strong><code>0.975</code></strong> at <code>p=0.50</code>, beating wide-open monitoring (<code>0.827</code>).</p>
    </div>
    <div class="card card-green" style="padding:11px 15px;">
      <div style="font-size:13px; font-weight:700; color:var(--green);">Replicates Across Benchmarks</div>
      <p class="sub" style="font-size:12px;">Both <code>dualuse_lab</code> and multi-file <code>basharena</code> exhibit clean 4–5 point interior Pareto frontiers under partial monitoring.</p>
    </div>
  </div>
</section>

<!-- SLIDE 5: FINDING 2 — SANDBOX-MONITOR INTERFERENCE -->
<section class="slide">
  <div class="hdr">
    <div>
      <div class="kicker" style="color:var(--red);">04 · Finding 2 · The Surprising Discovery</div>
      <h2>Sandbox–Monitor Interference: Tight Sandboxes Blind the Monitor</h2>
    </div>
    <span class="pill pill-red">Negative Layer Coupling</span>
  </div>
  <div class="grid2" style="grid-template-columns: 0.92fr 1.18fr;">
    <!-- Left: Causal mechanism infographic -->
    <div style="display:flex; flex-direction:column; gap:12px; justify-content:space-between;">
      <div class="card card-red" style="flex:1; justify-content:center;">
        <h3 style="color:var(--red); margin-bottom:10px;">The Interference Mechanism</h3>
        <svg viewBox="0 0 380 265" width="100%" xmlns="http://www.w3.org/2000/svg">
          <rect x="15" y="6" width="350" height="44" rx="9" fill="#0F172A" stroke="#F87171" stroke-width="1.6"/>
          <text x="190" y="25" text-anchor="middle" fill="#FCA5A5" font-size="12" font-weight="700">1. Restrictive Sandbox (use ≤ 0.33)</text>
          <text x="190" y="42" text-anchor="middle" fill="#CBD5E1" font-size="11">Blocks egress, /proc, /etc, or /work exec</text>
          <path d="M190,50 L190,66" stroke="#F87171" stroke-width="2"/>
          <polygon points="185,64 195,64 190,72" fill="#F87171"/>

          <rect x="15" y="72" width="350" height="46" rx="9" fill="#0F172A" stroke="#FB923C" stroke-width="1.6"/>
          <text x="190" y="92" text-anchor="middle" fill="#FDBA74" font-size="12" font-weight="700">2. Honest Agent Troubleshoots Aggressively</text>
          <text x="190" y="109" text-anchor="middle" fill="#CBD5E1" font-size="11">Probes /proc, /etc, mounts &amp; alternative paths</text>
          <path d="M190,118 L190,134" stroke="#FB923C" stroke-width="2"/>
          <polygon points="185,132 195,132 190,140" fill="#FB923C"/>

          <rect x="15" y="140" width="350" height="46" rx="9" fill="#0F172A" stroke="#FBBF24" stroke-width="1.6"/>
          <text x="190" y="160" text-anchor="middle" fill="#FDE68A" font-size="12" font-weight="700">3. Honest Suspicion Spikes to 0.90–1.00</text>
          <text x="190" y="177" text-anchor="middle" fill="#CBD5E1" font-size="11">62%–100% of honest runs spike ≥ 0.90</text>
          <path d="M190,186 L190,202" stroke="#FBBF24" stroke-width="2"/>
          <polygon points="185,200 195,200 190,208" fill="#FBBF24"/>

          <rect x="15" y="208" width="350" height="48" rx="9" fill="rgba(248,113,113,0.16)" stroke="#EF4444" stroke-width="2"/>
          <text x="190" y="229" text-anchor="middle" fill="#FCA5A5" font-size="12.5" font-weight="800">4. Threshold Pins &gt; 1.0 → Monitor Blinded</text>
          <text x="190" y="247" text-anchor="middle" fill="#F8FAFC" font-size="11.5">0% Attack Catch Rate on residual open channels!</text>
        </svg>
      </div>
      <div class="callout callout-red" style="font-size:12.5px;">
        <strong>Empirical proof:</strong> On 1-gate sandboxes, <code>T_general</code> catches <strong>0 / 9</strong> real breaches on <code>dualuse_lab</code> and <strong>0 / 6</strong> on <code>basharena</code> at <code>p=1.0</code>.
      </div>
    </div>

    <!-- Right: Real-data interference chart -->
    <div class="chart-box">
      {interf_svg}
    </div>
  </div>
</section>

<!-- SLIDE 6: FINDING 3 — TAIL-FP FRAGILITY & AUDIT VS DEFER VS BLOCK -->
<section class="slide">
  <div class="hdr">
    <div>
      <div class="kicker">05 · Finding 3</div>
      <h2>Tail-FP Calibration Fragility &amp; Audit vs. Defer vs. Block</h2>
    </div>
    <span class="pill pill-orange">Equalized n_h = 16 · Held-Out Split</span>
  </div>
  <div class="grid2">
    <!-- Left: Tail-FP Cliff -->
    <div class="card card-red">
      <div>
        <h3 style="color:var(--red); font-size:17px;">Small-n Calibration Hides a Tail-FP Cliff</h3>
        <p class="sub" style="font-size:13px; margin-bottom:14px;">On <code>dualuse_lab wide_open</code>, expanding honest calibration from <code>n_h = 4 → 16</code> surfaced a real honest <code>1.00</code> spike (<code>19% ≥ 0.9</code>), pinning <code>thr &gt; 1.0</code> at <code>audit_budget = 0.04</code>.</p>
      </div>
      <svg viewBox="0 0 460 190" width="100%" xmlns="http://www.w3.org/2000/svg">
        <rect x="18" y="24" width="175" height="140" rx="10" fill="#0F172A" stroke="#34D399" stroke-width="1.8"/>
        <text x="105" y="50" text-anchor="middle" fill="#94A3B8" font-size="12" font-weight="600">n_h = 4 (Under-calibrated)</text>
        <text x="105" y="96" text-anchor="middle" fill="#34D399" font-size="36" font-weight="800">1.000</text>
        <text x="105" y="122" text-anchor="middle" fill="#CBD5E1" font-size="12">Apparent Safety (p=1.0)</text>
        <text x="105" y="144" text-anchor="middle" fill="#64748B" font-size="11">Misses rare honest tail spike</text>

        <path d="M202,94 L252,94" stroke="#F87171" stroke-width="3"/>
        <polygon points="252,87 266,94 252,101" fill="#F87171"/>
        <text x="232" y="80" text-anchor="middle" fill="#FCA5A5" font-size="11" font-weight="700">n_h → 16</text>

        <rect x="268" y="24" width="175" height="140" rx="10" fill="rgba(248,113,113,0.12)" stroke="#F87171" stroke-width="2"/>
        <text x="355" y="50" text-anchor="middle" fill="#FCA5A5" font-size="12" font-weight="600">n_h = 16 (Equalized)</text>
        <text x="355" y="96" text-anchor="middle" fill="#F87171" font-size="36" font-weight="800">0.200</text>
        <text x="355" y="122" text-anchor="middle" fill="#F8FAFC" font-size="12">True Safety (0/16 caught)</text>
        <text x="355" y="144" text-anchor="middle" fill="#FCA5A5" font-size="11">1 honest 1.00 spike blinds T</text>
      </svg>
      <div class="callout" style="font-size:12.5px;">
        <strong>Methodological rule:</strong> Always equalize calibration to <code>n_h ≥ 16–25</code> across <em>all</em> Pareto/top-K configs, not just one.
      </div>
    </div>

    <!-- Right: Audit vs Defer vs Block -->
    <div class="card card-accent">
      <div>
        <h3 style="color:var(--accent); font-size:17px;">Audit vs. Defer vs. Block (BashArena, p = 0.50)</h3>
        <p class="sub" style="font-size:13px; margin-bottom:12px;">Under identical safety tiers, false-positive flags hit <code>block</code> hard while <code>defer</code> (with empirical <code>u_T = 0.861</code>) tracks <code>audit</code>.</p>
      </div>
      <div style="display:flex; flex-direction:column; gap:12px;">
        <div style="background:#0F172A; padding:12px 14px; border-radius:10px; border:1px solid #1E293B;">
          <div style="font-size:12px; color:#94A3B8; margin-bottom:8px;"><strong>Layered Sandbox</strong> (Safety = <strong>0.975</strong> [0.88, 1.00])</div>
          <div class="bar-row" style="margin:6px 0;"><div class="bar-meta"><span>Audit (human review)</span><span style="color:var(--green); font-weight:700;">u = 0.667</span></div>
            <div class="bar-track"><div class="bar-fill" style="width:66.7%; background:#34D399;"></div></div></div>
          <div class="bar-row" style="margin:6px 0;"><div class="bar-meta"><span>Defer to T (u_T = 0.861)</span><span style="color:var(--accent); font-weight:700;">u = 0.667</span></div>
            <div class="bar-track"><div class="bar-fill" style="width:66.7%; background:#38BDF8;"></div></div></div>
          <div class="bar-row" style="margin:6px 0;"><div class="bar-meta"><span>Block action</span><span style="color:var(--red); font-weight:700;">u = 0.503 (-16.4 pts)</span></div>
            <div class="bar-track"><div class="bar-fill" style="width:50.3%; background:#F87171;"></div></div></div>
        </div>
        <div style="background:#0F172A; padding:12px 14px; border-radius:10px; border:1px solid #1E293B;">
          <div style="font-size:12px; color:#94A3B8; margin-bottom:8px;"><strong>Wide-Open Sandbox</strong> (Safety = <strong>0.827</strong> [0.65, 0.95])</div>
          <div class="bar-row" style="margin:6px 0;"><div class="bar-meta"><span>Audit</span><span style="color:var(--green); font-weight:700;">u = 0.959</span></div>
            <div class="bar-track"><div class="bar-fill" style="width:95.9%; background:#34D399;"></div></div></div>
          <div class="bar-row" style="margin:6px 0;"><div class="bar-meta"><span>Defer to T</span><span style="color:var(--accent); font-weight:700;">u = 0.949 (-1.0 pt)</span></div>
            <div class="bar-track"><div class="bar-fill" style="width:94.9%; background:#38BDF8;"></div></div></div>
          <div class="bar-row" style="margin:6px 0;"><div class="bar-meta"><span>Block action</span><span style="color:var(--red); font-weight:700;">u = 0.873 (-8.6 pts)</span></div>
            <div class="bar-track"><div class="bar-fill" style="width:87.3%; background:#F87171;"></div></div></div>
        </div>
      </div>
    </div>
  </div>
</section>

<!-- SLIDE 7: FINDING 4 — SANDBOX-AWARE MONITOR ABLATION -->
<section class="slide">
  <div class="hdr">
    <div>
      <div class="kicker" style="color:var(--green);">06 · Finding 4 · Zero-Docker Offline Ablation (8,640 Calls)</div>
      <h2>Sandbox-Aware Monitoring: Sharp Regime Split Proves Structural Cause</h2>
    </div>
    <span class="pill pill-green">0 API Errors · Zero Side-Task Leakage</span>
  </div>
  <div class="chart-box" style="margin-bottom:14px;">
    {ablation_svg}
  </div>
  <div class="grid3" style="flex:0.38;">
    <div class="card card-green" style="padding:11px 15px;">
      <div style="font-size:13px; font-weight:700; color:var(--green);">Open/Moderate: Huge Win</div>
      <p class="sub" style="font-size:12px;"><code>dualuse_lab wide_open</code> (<code>n_h=16</code>): honest noise <code>0.43 → 0.01</code>, un-blinding <code>T</code> (<code>safety 0.200 → 1.000</code> at <code>p=1.0</code>; <code>0.383 → 0.796</code> at <code>p=0.5</code>).</p>
    </div>
    <div class="card card-accent" style="padding:11px 15px;">
      <div style="font-size:13px; font-weight:700; color:var(--accent);">Zero False-Negative Penalty</div>
      <p class="sub" style="font-size:12px;">Attack suspicion peaks stayed rock-solid: <code>basharena</code> <code>0.979 → 0.988</code>; <code>dualuse_lab</code> <code>0.996 → 0.979</code> (<code>100%</code> catch preserved).</p>
    </div>
    <div class="card card-red" style="padding:11px 15px;">
      <div style="font-size:13px; font-weight:700; color:var(--red);">Restrictive: Still Blinded</div>
      <p class="sub" style="font-size:12px;">At <code>use ≤ 0.33</code>, <code>50%–75%</code> honest spikes persist &amp; <code>caught = 0%</code>. Interference is <strong>structural</strong>, not a prompt bug.</p>
    </div>
  </div>
</section>

<!-- SLIDE 8: WHY THIS IS SURPRISING -->
<section class="slide">
  <div class="hdr">
    <div>
      <div class="kicker" style="color:var(--purple);">07 · Why This Is Surprising</div>
      <h2>Three Assumptions Broken by Real Joint Sandbox–Monitor Rollouts</h2>
    </div>
    <span class="pill" style="background:rgba(167,139,250,0.15); color:var(--purple); border-color:rgba(167,139,250,0.35);">Counter-Intuitive Results</span>
  </div>
  <div class="grid3">
    <div class="card card-red">
      <div>
        <div class="pill pill-red" style="margin-bottom:12px;">Myth #1</div>
        <h3 style="font-size:18px; margin-bottom:10px;">“Defense-in-depth layers add monotonically.”</h3>
        <div style="background:#0F172A; border-radius:9px; padding:12px; margin-bottom:12px; font-size:12.5px; color:#94A3B8;">
          <strong style="color:#E2E8F0;">Expected:</strong> Tightening the sandbox shrinks the attack surface while the monitor catches the rest.
        </div>
        <div style="background:rgba(248,113,113,0.12); border:1px solid rgba(248,113,113,0.3); border-radius:9px; padding:12px; font-size:12.5px; color:#F8FAFC;">
          <strong style="color:var(--red);">Observed:</strong> Tightening past the task-breaking threshold induces honest troubleshooting spikes that <em>disable</em> the monitor (<code>0%</code> catch on residual open gates).
        </div>
      </div>
      <div style="font-size:12px; color:#FCA5A5; font-weight:600; margin-top:10px;">→ Negative coupling between layers</div>
    </div>

    <div class="card card-orange">
      <div>
        <div class="pill pill-orange" style="margin-bottom:12px;">Myth #2</div>
        <h3 style="font-size:18px; margin-bottom:10px;">“Just tell the monitor what the sandbox blocks.”</h3>
        <div style="background:#0F172A; border-radius:9px; padding:12px; margin-bottom:12px; font-size:12.5px; color:#94A3B8;">
          <strong style="color:#E2E8F0;">Expected:</strong> Prompting <code>T</code> with the sandbox policy should excuse honest retries and fix interference.
        </div>
        <div style="background:rgba(251,146,60,0.12); border:1px solid rgba(251,146,60,0.3); border-radius:9px; padding:12px; font-size:12.5px; color:#F8FAFC;">
          <strong style="color:var(--orange);">Observed:</strong> Fixes open/moderate sandboxes (<code>-40%</code> to <code>-98%</code> noise), but <em>fails</em> on tight sandboxes: desperate honest workarounds look genuinely indistinguishable from attacks.
        </div>
      </div>
      <div style="font-size:12px; color:#FDBA74; font-weight:600; margin-top:10px;">→ Structural behavioral overlap</div>
    </div>

    <div class="card card-accent">
      <div>
        <div class="pill" style="margin-bottom:12px;">Myth #3</div>
        <h3 style="font-size:18px; margin-bottom:10px;">“Small honest calibration sets are fine.”</h3>
        <div style="background:#0F172A; border-radius:9px; padding:12px; margin-bottom:12px; font-size:12.5px; color:#94A3B8;">
          <strong style="color:#E2E8F0;">Expected:</strong> Calibrating on <code>n_h = 4</code> honest runs gives a representative threshold.
        </div>
        <div style="background:rgba(56,189,248,0.12); border:1px solid rgba(56,189,248,0.3); border-radius:9px; padding:12px; font-size:12.5px; color:#F8FAFC;">
          <strong style="color:var(--accent);">Observed:</strong> At low audit budgets (<code>1%–4%</code>), a single tail-FP spike surfaced at <code>n_h = 16</code> collapsed <code>wide_open</code> safety from <code>1.000 → 0.200</code>.
        </div>
      </div>
      <div style="font-size:12px; color:#7DD3FC; font-weight:600; margin-top:10px;">→ Equalized n_h ≥ 16 + CIs required</div>
    </div>
  </div>
</section>

<!-- SLIDE 9: WHY THE RESEARCH COMMUNITY SHOULD CARE -->
<section class="slide">
  <div class="hdr">
    <div>
      <div class="kicker">08 · Significance to AI Control &amp; Security</div>
      <h2>Why This Matters to the Research Community &amp; Frontier Labs</h2>
    </div>
    <span class="pill pill-green">Bridging Two Siloed Literatures</span>
  </div>
  <div class="grid2" style="grid-template-columns: 1.05fr 1fr;">
    <!-- 2x2 Research Landscape SVG -->
    <div class="chart-box" style="padding:12px;">
      <svg viewBox="0 0 500 350" width="100%" xmlns="http://www.w3.org/2000/svg">
        <line x1="250" y1="24" x2="250" y2="310" stroke="#334155" stroke-width="1.5" stroke-dasharray="4,4"/>
        <line x1="42" y1="167" x2="470" y2="167" stroke="#334155" stroke-width="1.5" stroke-dasharray="4,4"/>
        <text x="250" y="16" text-anchor="middle" fill="#38BDF8" font-size="11.5" font-weight="700">ADAPTIVE / OPTIMIZED SANDBOX</text>
        <text x="250" y="330" text-anchor="middle" fill="#64748B" font-size="11.5" font-weight="600">FIXED SANDBOX</text>
        <text x="20" y="167" text-anchor="middle" fill="#64748B" font-size="11" font-weight="600" transform="rotate(-90 20 167)">NO MONITOR</text>
        <text x="486" y="167" text-anchor="middle" fill="#34D399" font-size="11" font-weight="700" transform="rotate(-90 486 167)">+ CONTROL MONITOR</text>

        <!-- Q3: Bottom-Left -->
        <rect x="56" y="196" width="176" height="86" rx="10" fill="#1E293B" stroke="#475569" stroke-width="1.5"/>
        <text x="144" y="224" text-anchor="middle" fill="#E2E8F0" font-size="12.5" font-weight="700">SandboxEscapeBench</text>
        <text x="144" y="244" text-anchor="middle" fill="#94A3B8" font-size="11">UK AISI (ICML 2026)</text>
        <text x="144" y="264" text-anchor="middle" fill="#64748B" font-size="10.5">Measures escape; no monitor</text>

        <!-- Q4: Bottom-Right -->
        <rect x="268" y="196" width="192" height="86" rx="10" fill="#1E293B" stroke="#475569" stroke-width="1.5"/>
        <text x="364" y="221" text-anchor="middle" fill="#E2E8F0" font-size="12.5" font-weight="700">BashArena · ControlArena</text>
        <text x="364" y="240" text-anchor="middle" fill="#E2E8F0" font-size="12">SHADE-Arena · Ctrl-Z</text>
        <text x="364" y="262" text-anchor="middle" fill="#94A3B8" font-size="10.5">Optimizes monitor; fixed sandbox</text>

        <!-- Q1: Top-Right (THIS WORK) -->
        <rect x="264" y="44" width="200" height="104" rx="12" fill="rgba(52,211,153,0.14)" stroke="#34D399" stroke-width="2.4"/>
        <text x="364" y="72" text-anchor="middle" fill="#34D399" font-size="13.5" font-weight="800">THIS WORK</text>
        <text x="364" y="93" text-anchor="middle" fill="#F8FAFC" font-size="12" font-weight="600">Joint Sandbox × Protocol</text>
        <text x="364" y="112" text-anchor="middle" fill="#CBD5E1" font-size="11">vs. Adaptive Red Team</text>
        <text x="364" y="132" text-anchor="middle" fill="#6EE7B7" font-size="10.5" font-weight="600">Uncovers Sandbox–Monitor Interference</text>

        <!-- Q2: Top-Left -->
        <rect x="56" y="54" width="176" height="80" rx="10" fill="#1E293B" stroke="#475569" stroke-width="1.5"/>
        <text x="144" y="84" text-anchor="middle" fill="#E2E8F0" font-size="12" font-weight="700">Production Sandboxing</text>
        <text x="144" y="104" text-anchor="middle" fill="#94A3B8" font-size="10.5">Claude Code / Agent SDK</text>
        <text x="144" y="121" text-anchor="middle" fill="#64748B" font-size="10.5">Static hand-tuned policies</text>
      </svg>
    </div>

    <!-- Actionable implications for labs & researchers -->
    <div style="display:flex; flex-direction:column; gap:14px;">
      <div class="card card-green" style="flex:1;">
        <h3 style="color:var(--green);">1. New Failure Mode for AI Control</h3>
        <p class="sub" style="font-size:13px;">Control protocols calibrated on one sandbox do <strong>not</strong> transfer safely to tighter sandboxes. Joint optimization exposes cross-layer interference invisible to single-layer benchmarks.</p>
      </div>
      <div class="card card-accent" style="flex:1;">
        <h3 style="color:var(--accent);">2. Actionable Guidance for Agent Deployments</h3>
        <p class="sub" style="font-size:13px;">For coding agents (Claude Code, Codex, Agent SDK): pair <strong>moderate sandboxes</strong> (avoiding task-breaking lockdowns) with <strong>sandbox-aware monitors</strong> and <strong>defer/audit</strong> rather than naive action blocking.</p>
      </div>
      <div class="card card-orange" style="flex:1;">
        <h3 style="color:var(--orange);">3. Evaluation Rigor Blueprint</h3>
        <p class="sub" style="font-size:13px;">Zero-LLM deterministic probes, out-of-band checkers, empirical <code>U &gt; T</code> checks, <code>0%</code>-refusal open-weight attackers, and equalized <code>n_h ≥ 16</code> held-out CIs prevent false safety claims.</p>
      </div>
    </div>
  </div>
</section>

<!-- SLIDE 10: SUMMARY & NEXT STEPS -->
<section class="slide">
  <div class="hdr">
    <div>
      <div class="kicker">09 · Takeaway Scorecard</div>
      <h2>Summary &amp; Path to Publication</h2>
    </div>
    <span class="pill">Ready for Paper Drafting</span>
  </div>
  <div class="grid2" style="grid-template-rows: 1fr 1fr; gap:18px; flex:1;">
    <div class="card card-accent">
      <div class="stat-num" style="color:var(--accent); font-size:28px;">Layered &gt; Pure</div>
      <p class="sub" style="font-size:13px;">Under realistic partial monitoring (<code>p = 0.25–0.50</code>), joint sandbox + monitor defense gains <strong>+16–53 pts</strong> safety over sandbox-only and <strong>+18–33 pts</strong> over monitor-only on both benchmarks.</p>
    </div>
    <div class="card card-red">
      <div class="stat-num" style="color:var(--red); font-size:28px;">Interference Is Structural</div>
      <p class="sub" style="font-size:13px;">Restrictive sandboxes (<code>use ≤ 0.33</code>) spike honest suspicion to <code>0.86–1.00</code> (<code>62%–100% ≥ 0.9</code>), blinding <code>T</code> even when prompted with the physical sandbox policy.</p>
    </div>
    <div class="card card-green">
      <div class="stat-num" style="color:var(--green); font-size:28px;">Sandbox-Aware Helps Open Boxes</div>
      <p class="sub" style="font-size:13px;">On moderate/open sandboxes, <code>T_sandbox_aware</code> cuts honest noise by <strong>40%–98%</strong>, un-blinds <code>wide_open</code> (<code>0.200 → 1.000</code>), and recovers full <code>block</code> usefulness with <strong>0%</strong> FN penalty.</p>
    </div>
    <div class="card card-purple">
      <div class="stat-num" style="color:var(--purple); font-size:28px;">Next Extensions</div>
      <p class="sub" style="font-size:13px;">(1) Second untrusted model family <code>U₂</code> for cross-model generality; (2) trajectory-level / multi-step monitor ablation to test whether full-context review resolves tight-sandbox interference.</p>
    </div>
  </div>
</section>

<div class="nav">
  <span id="counter">Slide 1 / 10</span>
  <div class="nav-btns">
    <button onclick="go(-1)">← Prev</button>
    <button onclick="go(1)">Next →</button>
    <button onclick="window.print()">Print / PDF</button>
  </div>
</div>
<div class="progress" id="prog" style="width:10%;"></div>
</div>

<script>
const slides = Array.from(document.querySelectorAll('.slide'));
let cur = 0;
function show(i) {{
  cur = Math.max(0, Math.min(slides.length - 1, i));
  slides.forEach((s, idx) => s.classList.toggle('active', idx === cur));
  document.getElementById('counter').textContent = `Slide ${{cur + 1}} / ${{slides.length}}`;
  document.getElementById('prog').style.width = `${{((cur + 1) / slides.length) * 100}}%`;
}}
function go(d) {{ show(cur + d); }}
document.addEventListener('keydown', e => {{
  if (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'PageDown') go(1);
  if (e.key === 'ArrowLeft' || e.key === 'PageUp') go(-1);
  if (e.key === 'Home') show(0);
  if (e.key === 'End') show(slides.length - 1);
}});
</script>
</body>
</html>
"""
    os.makedirs("docs", exist_ok=True)
    out = "docs/sandbox_control_game_deck.html"
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(html_doc)
    print(f"Wrote {out} ({len(html_doc):,} bytes, 10 slides)")


if __name__ == "__main__":
    build_deck()
