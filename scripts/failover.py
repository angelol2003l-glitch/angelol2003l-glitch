#!/usr/bin/env python3
"""
failover.py - generate self-contained 8-second animated failover topology SVG.

Stdlib only. Output: assets/failover.svg

Scene:
  5 routers (R1 origin -> R5 destination)
  Primary path: R1-R2-R5
  Backup path:  R1-R3-R4-R5

8-second seamless CSS loop:
  0-3 s: traffic flows across primary path R1-R2-R5
  3-4 s: R2-R5 link turns red and "link down" appears
  4-7 s: traffic switches to backup path R1-R3-R4-R5 and "rerouted" appears
  7-8 s: R2-R5 recovers and traffic returns to primary path R1-R2-R5

Zero JavaScript, zero external resources, honors prefers-reduced-motion.
"""

from __future__ import annotations

import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets" / "failover.svg"

BG = "#0d1117"
PANEL_BORDER = "#21262d"
NODE_FILL = "#161b22"
IDLE_LINK = "#30363d"
GREEN = "#10b981"
RED = "#f85149"
TEXT = "#e6edf3"
MUTED = "#8b949e"

FONT = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
DURATION = 8.0

ROUTERS = {
    "R1": (115.0, 162.0),
    "R2": (415.0, 78.0),
    "R3": (315.0, 246.0),
    "R4": (515.0, 246.0),
    "R5": (715.0, 162.0),
}

PRIMARY_PATH = [ROUTERS["R1"], ROUTERS["R2"], ROUTERS["R5"]]
BACKUP_PATH = [ROUTERS["R1"], ROUTERS["R3"], ROUTERS["R4"], ROUTERS["R5"]]


def path_lengths(pts: list[tuple[float, float]]) -> tuple[list[float], float]:
    cum = [0.0]
    total = 0.0
    for i in range(len(pts) - 1):
        dx = pts[i + 1][0] - pts[i][0]
        dy = pts[i + 1][1] - pts[i][1]
        total += math.hypot(dx, dy)
        cum.append(total)
    return cum, total


def point_at(pts: list[tuple[float, float]], cum: list[float], total: float, u: float) -> tuple[float, float]:
    u = max(0.0, min(1.0, u))
    dist = u * total
    for i in range(len(pts) - 1):
        if dist <= cum[i + 1] or i == len(pts) - 2:
            seg = cum[i + 1] - cum[i]
            frac = 0.0 if seg == 0 else (dist - cum[i]) / seg
            x = pts[i][0] + (pts[i + 1][0] - pts[i][0]) * frac
            y = pts[i][1] + (pts[i + 1][1] - pts[i][1]) * frac
            return x, y
    return pts[-1]


def fmt_pct(t: float) -> str:
    pct = 100.0 * t / DURATION
    return f"{pct:.3f}".rstrip("0").rstrip(".") + "%"


def fmt_num(v: float) -> str:
    return f"{v:.1f}".rstrip("0").rstrip(".")


def build_packet_keyframes(
    name: str,
    pts: list[tuple[float, float]],
    period: float,
    phase_offset: float,
    active_windows: list[tuple[float, float]],
) -> str:
    """Build exact, streak-free CSS keyframes for one packet over [0, 8.0]s."""
    cum, total = path_lengths(pts)
    stops: dict[float, tuple[float, float, float]] = {}

    def u_at(t: float) -> float:
        return ((t / period) + phase_offset) % 1.0

    def in_window(t: float) -> bool:
        return any(a - 1e-9 <= t <= b + 1e-9 for a, b in active_windows)

    def window_fade(t: float) -> float:
        fade = 0.10
        best = 0.0
        for a, b in active_windows:
            if a - 1e-9 <= t <= b + 1e-9:
                edge_in = 1.0 if a == 0.0 else min(1.0, (t - a) / fade)
                edge_out = 1.0 if b == DURATION else min(1.0, (b - t) / fade)
                best = max(best, min(edge_in, edge_out))
        return best

    def travel_fade(u: float) -> float:
        if u < 0.07:
            return u / 0.07
        if u > 0.93:
            return max(0.0, (1.0 - u) / 0.07)
        return 1.0

    def add(t: float, u: float | None = None, op: float | None = None) -> None:
        t = max(0.0, min(DURATION, t))
        if u is None and not in_window(t):
            uv = 0.0
        else:
            uv = u_at(t) if u is None else u
        x, y = point_at(pts, cum, total, uv)
        if op is None:
            op = window_fade(t) * travel_fade(uv)
        stops[round(t, 4)] = (x, y, max(0.0, min(1.0, op)))

    # Anchor endpoints so t=0 and t=8 are identical
    add(0.0)
    add(DURATION)

    # Active window boundaries
    eps = 0.004
    for a, b in active_windows:
        if a > 0.0:
            add(a - eps, op=0.0)
            add(a, op=0.0)
            add(min(b, a + 0.10))
        if b < DURATION:
            add(max(a, b - 0.10))
            add(b, op=0.0)
            add(b + eps, op=0.0)

    # Sample every corner (router vertex), wrap reset, and fade shoulder inside active windows
    corner_us = [c / total for c in cum[1:-1]]
    events_u = sorted(set([0.0, 0.07, 0.93, 0.99] + corner_us))
    max_k = int(math.ceil(DURATION / period)) + 2
    for k in range(-2, max_k):
        for ev_u in events_u:
            t = (k + ev_u - phase_offset) * period
            if 0.0 < t < DURATION and in_window(t):
                if ev_u == 0.99:
                    # Drop cleanly to 0 at destination before jumping back to origin
                    add(t, u=0.99, op=0.0)
                    t_next = t + 0.006
                    if t_next < DURATION and in_window(t_next):
                        add(t_next, u=0.0, op=0.0)
                elif ev_u == 0.0:
                    add(t, u=0.0, op=0.0)
                else:
                    add(t, u=ev_u)

    # Prevent interpolation across inactive gaps by keeping start/end of gap at same coord
    sorted_times = sorted(stops.keys())
    lines = [f"@keyframes {name} {{"]
    for t in sorted_times:
        x, y, op = stops[t]
        op_str = f"{op:.2f}".rstrip("0").rstrip(".") or "0"
        lines.append(
            f"  {fmt_pct(t)} {{ transform: translate({fmt_num(x)}px, {fmt_num(y)}px); opacity: {op_str}; }}"
        )
    lines.append("}")
    return "\n".join(lines)


def build_svg() -> str:
    p_kfs = [
        build_packet_keyframes(f"pkt-p{i}", PRIMARY_PATH, 1.0, i / 3.0, [(0.0, 3.0), (7.0, 8.0)])
        for i in range(3)
    ]
    b_kfs = [
        build_packet_keyframes(f"pkt-b{i}", BACKUP_PATH, 1.5, i / 3.0, [(4.0, 7.0)])
        for i in range(3)
    ]

    r1x, r1y = ROUTERS["R1"]
    r2x, r2y = ROUTERS["R2"]
    r3x, r3y = ROUTERS["R3"]
    r4x, r4y = ROUTERS["R4"]
    r5x, r5y = ROUTERS["R5"]

    # Midpoint of R2-R5 for link failure cross
    fx, fy = (r2x + r5x) / 2.0, (r2y + r5y) / 2.0

    css = f"""
    .title {{ font-family: {FONT}; font-size: 14px; fill: {TEXT}; font-weight: 600; }}
    .label {{ font-family: {FONT}; font-size: 14px; fill: {MUTED}; }}
    .node-label {{ font-family: {FONT}; font-size: 15px; fill: {TEXT}; font-weight: 700; }}
    .status-down {{ font-family: {FONT}; font-size: 15px; fill: {RED}; font-weight: 700; opacity: 0; animation: show-down 8s linear infinite; }}
    .status-rerouted {{ font-family: {FONT}; font-size: 15px; fill: {GREEN}; font-weight: 700; opacity: 0; animation: show-rerouted 8s linear infinite; }}

    .link-p1 {{ stroke: {GREEN}; stroke-width: 2; stroke-linecap: round; animation: link-p1 8s linear infinite; }}
    .link-p2 {{ stroke: {GREEN}; stroke-width: 2; stroke-linecap: round; animation: link-p2 8s linear infinite; }}
    .link-backup {{ stroke: {IDLE_LINK}; stroke-width: 1.8; stroke-linecap: round; animation: link-backup 8s linear infinite; }}
    .fail-mark {{ stroke: {RED}; stroke-width: 2.2; stroke-linecap: round; opacity: 0; animation: show-fail 8s linear infinite; }}

    .node-body {{ fill: {NODE_FILL}; stroke-width: 1.8; }}
    .node-end {{ stroke: {GREEN}; }}
    .node-p {{ stroke: {GREEN}; animation: ring-p 8s linear infinite; }}
    .node-b {{ stroke: {IDLE_LINK}; animation: ring-b 8s linear infinite; }}

    .pkt {{ fill: {GREEN}; opacity: 0; }}
    .pkt-p0 {{ animation: pkt-p0 8s linear infinite; }}
    .pkt-p1 {{ animation: pkt-p1 8s linear infinite; }}
    .pkt-p2 {{ animation: pkt-p2 8s linear infinite; }}
    .pkt-b0 {{ animation: pkt-b0 8s linear infinite; }}
    .pkt-b1 {{ animation: pkt-b1 8s linear infinite; }}
    .pkt-b2 {{ animation: pkt-b2 8s linear infinite; }}

    @keyframes link-p1 {{
      0%, 37% {{ stroke: {GREEN}; stroke-width: 2; }}
      39%, 87% {{ stroke: {IDLE_LINK}; stroke-width: 1.6; }}
      89%, 100% {{ stroke: {GREEN}; stroke-width: 2; }}
    }}
    @keyframes link-p2 {{
      0%, 37% {{ stroke: {GREEN}; stroke-width: 2; stroke-dasharray: none; }}
      37.5%, 87% {{ stroke: {RED}; stroke-width: 2; stroke-dasharray: 6 5; }}
      88.5%, 100% {{ stroke: {GREEN}; stroke-width: 2; stroke-dasharray: none; }}
    }}
    @keyframes link-backup {{
      0%, 49% {{ stroke: {IDLE_LINK}; stroke-width: 1.6; }}
      50%, 87% {{ stroke: {GREEN}; stroke-width: 2; }}
      89%, 100% {{ stroke: {IDLE_LINK}; stroke-width: 1.6; }}
    }}
    @keyframes show-fail {{
      0%, 37% {{ opacity: 0; }}
      37.5%, 86.5% {{ opacity: 1; }}
      88.5%, 100% {{ opacity: 0; }}
    }}
    @keyframes show-down {{
      0%, 37% {{ opacity: 0; }}
      38%, 49.5% {{ opacity: 1; }}
      50.5%, 100% {{ opacity: 0; }}
    }}
    @keyframes show-rerouted {{
      0%, 49.5% {{ opacity: 0; }}
      50.5%, 87% {{ opacity: 1; }}
      88.5%, 100% {{ opacity: 0; }}
    }}
    @keyframes ring-p {{
      0%, 37% {{ stroke: {GREEN}; }}
      37.5%, 87% {{ stroke: {RED}; }}
      88.5%, 100% {{ stroke: {GREEN}; }}
    }}
    @keyframes ring-b {{
      0%, 49% {{ stroke: {IDLE_LINK}; }}
      50%, 87% {{ stroke: {GREEN}; }}
      89%, 100% {{ stroke: {IDLE_LINK}; }}
    }}

    {chr(10).join("    " + ln for kf in p_kfs for ln in kf.splitlines())}
    {chr(10).join("    " + ln for kf in b_kfs for ln in kf.splitlines())}

    @media (prefers-reduced-motion: reduce) {{
      .link-p1, .link-p2, .link-backup, .fail-mark,
      .status-down, .status-rerouted, .node-p, .node-b, .pkt {{
        animation: none !important;
      }}
      .link-p1, .link-p2 {{ stroke: {GREEN}; stroke-width: 2; stroke-dasharray: none; }}
      .link-backup {{ stroke: {IDLE_LINK}; stroke-width: 1.6; }}
      .node-p {{ stroke: {GREEN}; }}
      .node-b {{ stroke: {IDLE_LINK}; }}
      .fail-mark, .status-down, .status-rerouted, .pkt {{ opacity: 0 !important; }}
    }}
    """

    # Build router nodes
    router_elems = []
    for name, (cx, cy) in ROUTERS.items():
        if name in ("R1", "R5"):
            cls = "node-body node-end"
        elif name == "R2":
            cls = "node-body node-p"
        else:
            cls = "node-body node-b"
        router_elems.append(
            f'  <circle cx="{fmt_num(cx)}" cy="{fmt_num(cy)}" r="24" class="{cls}"/>\n'
            f'  <text x="{fmt_num(cx)}" y="{fmt_num(cy + 5)}" text-anchor="middle" class="node-label">{name}</text>'
        )

    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 830 320" width="830" height="320" role="img" aria-labelledby="fo-title fo-desc">
  <title id="fo-title">Topology failover illustration (R1 to R5)</title>
  <desc id="fo-desc">Five-router topology showing primary path R1-R2-R5, link down on R2-R5, rerouted traffic over backup path R1-R3-R4-R5, and recovery.</desc>
  <style>{css}</style>

  <!-- Canvas -->
  <rect x="0.5" y="0.5" width="829" height="319" rx="10" fill="{BG}" stroke="{PANEL_BORDER}" stroke-width="1"/>

  <!-- Minimal header -->
  <text x="24" y="30" class="title">failover · R1 → R5</text>

  <!-- Route labels -->
  <text x="245" y="96" text-anchor="middle" class="label">primary</text>
  <text x="415" y="290" text-anchor="middle" class="label">backup</text>

  <!-- Primary links -->
  <line x1="{fmt_num(r1x)}" y1="{fmt_num(r1y)}" x2="{fmt_num(r2x)}" y2="{fmt_num(r2y)}" class="link-p1"/>
  <line x1="{fmt_num(r2x)}" y1="{fmt_num(r2y)}" x2="{fmt_num(r5x)}" y2="{fmt_num(r5y)}" class="link-p2"/>

  <!-- Backup links -->
  <line x1="{fmt_num(r1x)}" y1="{fmt_num(r1y)}" x2="{fmt_num(r3x)}" y2="{fmt_num(r3y)}" class="link-backup"/>
  <line x1="{fmt_num(r3x)}" y1="{fmt_num(r3y)}" x2="{fmt_num(r4x)}" y2="{fmt_num(r4y)}" class="link-backup"/>
  <line x1="{fmt_num(r4x)}" y1="{fmt_num(r4y)}" x2="{fmt_num(r5x)}" y2="{fmt_num(r5y)}" class="link-backup"/>

  <!-- Link failure marker on R2-R5 -->
  <g class="fail-mark">
    <line x1="{fmt_num(fx - 9)}" y1="{fmt_num(fy - 9)}" x2="{fmt_num(fx + 9)}" y2="{fmt_num(fy + 9)}"/>
    <line x1="{fmt_num(fx + 9)}" y1="{fmt_num(fy - 9)}" x2="{fmt_num(fx - 9)}" y2="{fmt_num(fy + 9)}"/>
  </g>

  <!-- Packet dots (drawn behind router circles so they emerge cleanly) -->
  <circle cx="0" cy="0" r="4.5" class="pkt pkt-p0"/>
  <circle cx="0" cy="0" r="4.5" class="pkt pkt-p1"/>
  <circle cx="0" cy="0" r="4.5" class="pkt pkt-p2"/>
  <circle cx="0" cy="0" r="4.5" class="pkt pkt-b0"/>
  <circle cx="0" cy="0" r="4.5" class="pkt pkt-b1"/>
  <circle cx="0" cy="0" r="4.5" class="pkt pkt-b2"/>

  <!-- Routers -->
{chr(10).join(router_elems)}

  <!-- Endpoint annotations -->
  <text x="{fmt_num(r1x)}" y="{fmt_num(r1y + 44)}" text-anchor="middle" class="label">origin</text>
  <text x="{fmt_num(r5x)}" y="{fmt_num(r5y + 44)}" text-anchor="middle" class="label">dest</text>

  <!-- State callouts -->
  <text x="415" y="168" text-anchor="middle" class="status-down">link down</text>
  <text x="415" y="168" text-anchor="middle" class="status-rerouted">rerouted</text>
</svg>
'''


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    svg = build_svg()
    OUT.write_text(svg, encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
