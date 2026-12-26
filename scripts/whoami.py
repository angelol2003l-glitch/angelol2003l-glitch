#!/usr/bin/env python3
"""
whoami.py - generate dark and light $ whoami terminal SVG cards. Stdlib only.

Outputs:
  assets/whoami-dark.svg
  assets/whoami-light.svg
"""

from __future__ import annotations

import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"

W, H = 960, 390

THEMES = {
    "dark": {
        "bg": "#151517",
        "panel": "#1C1C1E",
        "border_a": "#10B981",
        "border_b": "#5C5C62",
        "box_stroke": "#10B981",
        "divider": "#2E2E32",
        "grid": "#26262B",
        "grid_axis": "#3E3E42",
        "muted": "#8E8E93",
        "text": "#D4D4D4",
        "title": "#F4F4F5",
        "prompt": "#34D399",
        "key": "#10B981",
        "val_primary": "#6EE7B7",
        "val_secondary": "#94A3B8",
        "wave_main": "#34D399",
        "wave_alt": "#6EE7B7",
        "wave_dim": "#10B981",
        "glow_opacity": "0.55",
    },
    "light": {
        "bg": "#FFFFFF",
        "panel": "#F9FAFB",
        "border_a": "#059669",
        "border_b": "#94A3B8",
        "box_stroke": "#059669",
        "divider": "#E5E7EB",
        "grid": "#E5E7EB",
        "grid_axis": "#CBD5E1",
        "muted": "#6B7280",
        "text": "#374151",
        "title": "#111827",
        "prompt": "#047857",
        "key": "#059669",
        "val_primary": "#047857",
        "val_secondary": "#475569",
        "wave_main": "#059669",
        "wave_alt": "#047857",
        "wave_dim": "#10B981",
        "glow_opacity": "0.18",
    },
}


def build_wave(x0: float, x1: float, cy: float, amp: float, cycles: float,
               phase: float = 0.0, envelope: bool = True, steps: int = 120) -> str:
    pts = []
    span = x1 - x0
    for i in range(steps + 1):
        u = i / steps
        x = x0 + u * span
        env = math.sin(math.pi * u) ** 0.7 if envelope else 1.0
        y = cy - math.sin(u * cycles * 2.0 * math.pi + phase) * amp * env
        cmd = "M" if i == 0 else "L"
        pts.append(f"{cmd}{x:.1f} {y:.1f}")
    return "".join(pts)


def render(theme_name: str) -> str:
    t = THEMES[theme_name]
    gid = f"whoami-border-{theme_name}"
    glow = f"whoami-glow-{theme_name}"
    clip = f"scope-clip-{theme_name}"

    # Oscilloscope graticule inside x=669..913, y=132..268 (244x136)
    gx0, gy0, gw, gh = 669, 132, 244, 136
    gx1, gy1 = gx0 + gw, gy0 + gh
    cy = gy0 + gh / 2

    grid_lines = []
    for i in range(1, 6):
        vx = gx0 + gw * i / 6
        stroke = t["grid_axis"] if i == 3 else t["grid"]
        grid_lines.append(f'<line x1="{vx:.1f}" y1="{gy0}" x2="{vx:.1f}" y2="{gy1}" stroke="{stroke}" stroke-width="1"/>')
    for j in range(1, 4):
        hy = gy0 + gh * j / 4
        stroke = t["grid_axis"] if j == 2 else t["grid"]
        grid_lines.append(f'<line x1="{gx0}" y1="{hy:.1f}" x2="{gx1}" y2="{hy:.1f}" stroke="{stroke}" stroke-width="1"/>')
    # Tiny ticks on center axis
    ticks = []
    for k in range(1, 24):
        tx = gx0 + gw * k / 24
        ticks.append(f"M{tx:.1f} {cy - 3:.1f}V{cy + 3:.1f}")

    # Seamless scrolling waveforms (drawn twice width inside clipPath)
    w_main = build_wave(gx0, gx0 + gw * 2, cy, amp=40, cycles=6.0, phase=0.0, envelope=False, steps=200)
    w_alt = build_wave(gx0, gx0 + gw * 2, cy, amp=26, cycles=4.0, phase=1.1, envelope=False, steps=160)
    w_env = build_wave(gx0, gx1, cy, amp=44, cycles=5.0, phase=0.4, envelope=True, steps=120)

    # Pulse marker travels along a subtle telemetry sweep line
    mono = 'font-family="ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"'

    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="title-{theme_name} desc-{theme_name}">
  <title id="title-{theme_name}">Angelo López — IT Infrastructure, Cloud &amp; Network Engineering</title>
  <desc id="desc-{theme_name}">Terminal card showing Angelo López's profile, UNMSM and IEEE AP-S background, technical focus, and an RF/telemetry oscilloscope runtime panel.</desc>
  <defs>
    <linearGradient id="{gid}" x1="0" x2="1" y1="0" y2="1">
      <stop offset="0%" stop-color="{t['border_a']}" stop-opacity="0.9"/>
      <stop offset="100%" stop-color="{t['border_b']}" stop-opacity="0.65"/>
    </linearGradient>
    <filter id="{glow}" x="-20%" y="-40%" width="140%" height="180%">
      <feGaussianBlur stdDeviation="2.4" result="blur"/>
      <feMerge>
        <feMergeNode in="blur"/>
        <feMergeNode in="SourceGraphic"/>
      </feMerge>
    </filter>
    <clipPath id="{clip}">
      <rect x="{gx0}" y="{gy0}" width="{gw}" height="{gh}" rx="6"/>
    </clipPath>
  </defs>

  <!-- Outer shell -->
  <rect width="{W}" height="{H}" rx="18" fill="{t['bg']}"/>
  <rect x="9" y="9" width="{W - 18}" height="{H - 18}" rx="13" fill="none" stroke="url(#{gid})" stroke-width="1.8"/>

  <!-- Top chrome -->
  <circle cx="35" cy="35" r="5" fill="#FF5F57"/>
  <circle cx="54" cy="35" r="5" fill="#FEBC2E"/>
  <circle cx="73" cy="35" r="5" fill="#10B981"/>
  <text x="98" y="40" fill="{t['muted']}" {mono} font-size="14.5">angelol2003l-glitch  ·  profile shell  ·  online</text>
  <text x="928" y="40" text-anchor="end" fill="{t['prompt']}" {mono} font-size="12.5" font-weight="600">● NOC READY</text>
  <path d="M29 58H931" stroke="{t['divider']}" stroke-width="1.2"/>

  <!-- Left panel: whoami -->
  <rect x="29" y="78" width="594" height="276" rx="10" fill="{t['panel']}" stroke="{t['box_stroke']}" stroke-width="1.3" stroke-opacity="0.7"/>
  <text x="48" y="110" fill="{t['prompt']}" {mono} font-size="19" font-weight="700">❯ whoami</text>
  <text x="48" y="142" fill="{t['title']}" {mono} font-size="17.5" font-weight="600">angelo_lópez</text>
  <text x="184" y="142" fill="{t['muted']}" {mono} font-size="16">—</text>
  <text x="206" y="142" fill="{t['val_primary']}" {mono} font-size="16.2">IT Infra, Cloud &amp; Network Eng.</text>

  <path d="M48 162H604" stroke="{t['divider']}" stroke-width="1"/>
  <text x="48" y="191" fill="{t['muted']}" {mono} font-size="15.5">context:</text>
  <text x="148" y="191" fill="{t['text']}" {mono} font-size="15.5">Lima, Perú · UNMSM (Telecom · 8vo ciclo)</text>

  <text x="48" y="218" fill="{t['muted']}" {mono} font-size="15.5">role:</text>
  <text x="148" y="218" fill="{t['val_primary']}" {mono} font-size="15.5">Director de Proyectos · IEEE AP-S UNMSM</text>

  <text x="48" y="245" fill="{t['muted']}" {mono} font-size="15.5">mission:</text>
  <text x="148" y="245" fill="{t['val_secondary']}" {mono} font-size="15.2">construir redes e infra confiables y auto.</text>

  <text x="48" y="280" fill="{t['prompt']}" {mono} font-size="18.5" font-weight="700">❯ ls expertise/</text>
  <text x="48" y="309" fill="{t['key']}" {mono} font-size="15" font-weight="600">networking/</text>
  <text x="192" y="309" fill="{t['text']}" {mono} font-size="14.8">OSPF · eBGP · BFD · Containerlab · SDN*</text>
  <text x="48" y="335" fill="{t['key']}" {mono} font-size="15" font-weight="600">cloud-devops/</text>
  <text x="192" y="335" fill="{t['text']}" {mono} font-size="14.8">AWS · Linux · Docker · CI/CD · Observability</text>

  <!-- Right panel: signal runtime (RF / Telemetry Oscilloscope) -->
  <rect x="651" y="78" width="280" height="276" rx="10" fill="{t['panel']}" stroke="{t['box_stroke']}" stroke-width="1.3" stroke-opacity="0.7"/>
  <text x="671" y="109" fill="{t['title']}" {mono} font-size="16" font-weight="700">signal runtime</text>
  <circle cx="905" cy="103" r="4" fill="{t['wave_main']}">
    <animate attributeName="opacity" values="1;0.35;1" dur="2.2s" repeatCount="indefinite"/>
  </circle>

  <!-- Oscilloscope viewport -->
  <rect x="{gx0}" y="{gy0}" width="{gw}" height="{gh}" rx="6" fill="{t['bg']}" stroke="{t['divider']}" stroke-width="1"/>
  {''.join(grid_lines)}
  <path d="{''.join(ticks)}" stroke="{t['grid_axis']}" stroke-width="1"/>

  <g clip-path="url(#{clip})">
    <!-- Secondary phase wave -->
    <path d="{w_alt}" fill="none" stroke="{t['val_secondary']}" stroke-width="1.6" opacity="0.42">
      <animateTransform attributeName="transform" type="translate" from="0 0" to="-{gw} 0" dur="10s" repeatCount="indefinite"/>
    </path>
    <!-- Modulated envelope carrier -->
    <path d="{w_env}" fill="none" stroke="{t['wave_dim']}" stroke-width="1.4" stroke-dasharray="4 4" opacity="0.55"/>
    <!-- Primary emerald RF / telemetry wave -->
    <path d="{w_main}" fill="none" stroke="{t['wave_main']}" stroke-width="2.4" filter="url(#{glow})" opacity="{0.95}">
      <animateTransform attributeName="transform" type="translate" from="0 0" to="-{gw} 0" dur="6.5s" repeatCount="indefinite"/>
    </path>
    <!-- Sweep beam -->
    <line x1="{gx0}" y1="{gy0}" x2="{gx0}" y2="{gy1}" stroke="{t['wave_alt']}" stroke-width="1.2" opacity="0.35">
      <animate attributeName="x1" values="{gx0};{gx1};{gx0}" dur="5.2s" repeatCount="indefinite"/>
      <animate attributeName="x2" values="{gx0};{gx1};{gx0}" dur="5.2s" repeatCount="indefinite"/>
    </line>
  </g>

  <!-- Readout metrics -->
  <text x="671" y="294" fill="{t['prompt']}" {mono} font-size="12" font-weight="600">CH1 · RF/NET</text>
  <text x="911" y="294" text-anchor="end" fill="{t['muted']}" {mono} font-size="11.5">SNR +28dB</text>
  <text x="671" y="313" fill="{t['muted']}" {mono} font-size="11.5">RX/TX · telemetry</text>
  <text x="911" y="313" text-anchor="end" fill="{t['val_primary']}" {mono} font-size="11.5">LOCKED</text>
  <path d="M671 324H911" stroke="{t['divider']}" stroke-width="1"/>
  <text x="671" y="341" fill="{t['muted']}" {mono} font-size="11.5">status: aprendiendo y construyendo</text>
</svg>
'''


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    for theme in ("dark", "light"):
        out = ASSETS / f"whoami-{theme}.svg"
        out.write_text(render(theme), encoding="utf-8")
        print(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
