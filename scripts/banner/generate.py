#!/usr/bin/env python3
"""Generate animated Graphite + Emerald NOC GitHub profile hero banners.

Run from the repository root:
    uv run --with numpy --with pillow --with scipy python scripts/banner/generate.py
or after installing scripts/banner/requirements.txt:
    python scripts/banner/generate.py

Reuses a single set of 600 particles across:
    Python -> Linux -> Docker -> AWS -> AL -> Python
Each figure holds for 2 s and transitions for 1 s (15 s continuous SMIL loop).
"""

from __future__ import annotations

import html
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets"
LOGOS = Path(__file__).resolve().parent / "logos"

W, H = 1180, 610
PARTICLE_COUNT = 600
HOLD_SECONDS = 2.0
TRANSITION_SECONDS = 1.0
SEQUENCE = ("python", "linux", "docker", "aws", "al")
LABELS = {
    "python": "Python",
    "linux": "Linux",
    "docker": "Docker",
    "aws": "AWS",
    "al": "AL",
}

# Viewport inside left VISUAL.MAP panel where silhouettes sit (leaves room below for label)
VIEW_CX, VIEW_CY = 244.0, 314.0
VIEW_SIZE = 286.0

YAML_ROWS = [
    (0, "profile", ""),
    (1, "subject", "Angelo López"),
    (1, "role", "IT Infra · Cloud · Network & DevOps"),
    (1, "origin", "Lima, Perú · UNMSM (8vo ciclo)"),
    (1, "leadership", "Director de Proyectos · IEEE AP-S"),
    (1, "focus", "Redes · Cloud · Automatización · Observabilidad"),
    (1, "website", "angelolopez.dev"),
    (0, "stack", ""),
    (1, "networking", "FRRouting (OSPF/eBGP/BFD) · Containerlab"),
    (1, "cloud_infra", "AWS · Linux · Windows Server"),
    (1, "containers", "Docker · GitHub Actions · Kubernetes*"),
    (1, "observability", "Prometheus · Grafana · Alertmanager"),
    (1, "automation", "Python · Bash · Terraform*"),
    (0, "contact", ""),
    (1, "portfolio", "angelolopez.dev/es"),
    (1, "linkedin", "/in/angelo-stephano-lopez-escobar"),
    (1, "timezone", "UTC-5 · Lima"),
]

THEMES = {
    "dark": {
        "bg": "#0A0A0A",
        "panel": "#151517",
        "panel2": "#1C1C1E",
        "line": "#2E2E32",
        "border": "#3E3E42",
        "muted": "#8E8E93",
        "text": "#F4F4F5",
        "copy": "#D4D4D4",
        "accent": "#10B981",
        "bright": "#34D399",
        "chrome": "#6EE7B7",
        "slate": "#94A3B8",
        "shadow": "#000000",
        "pill_text": "#0A0A0A",
    },
    "light": {
        "bg": "#F4F4F5",
        "panel": "#FFFFFF",
        "panel2": "#F9FAFB",
        "line": "#D4D4D8",
        "border": "#CBD5E1",
        "muted": "#6B7280",
        "text": "#111827",
        "copy": "#374151",
        "accent": "#059669",
        "bright": "#047857",
        "chrome": "#047857",
        "slate": "#475569",
        "shadow": "#9CA3AF",
        "pill_text": "#FFFFFF",
    },
}


def draw_thick_polyline(
    draw: ImageDraw.ImageDraw,
    pts: list[tuple[float, float]],
    width: int,
    fill: int = 255,
) -> None:
    """Draw a bold polyline with rounded bevel joints."""
    draw.line(pts, fill=fill, width=width, joint="curve")
    r = width / 2.0
    for x, y in pts:
        draw.ellipse((x - r, y - r, x + r, y + r), fill=fill)


def build_al_mask(size: int = 400) -> np.ndarray:
    """Render Angelo's exact AL monogram (from angelolopez.dev) as a boolean mask."""
    img = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(img)

    # Original path viewBox 0 0 112 80:
    # M5 73 L35 7 L45 7 L74 73  |  M19 47 L61 47  |  M80 7 L80 73 L107 73
    scale = (size * 0.86) / 102.0
    ox = (size - 112 * scale) / 2.0
    oy = (size - 80 * scale) / 2.0

    def tx(x: float, y: float) -> tuple[float, float]:
        return (ox + x * scale, oy + y * scale)

    stroke = round(10.5 * scale)
    draw_thick_polyline(draw, [tx(5, 73), tx(35, 7), tx(45, 7), tx(74, 73)], stroke)
    draw_thick_polyline(draw, [tx(19, 47), tx(61, 47)], round(stroke * 0.92))
    draw_thick_polyline(draw, [tx(80, 7), tx(80, 73), tx(107, 73)], stroke)

    return np.asarray(img) > 127


def load_logo_mask(name: str, size: int = 400) -> np.ndarray:
    """Load PNG silhouette centered on a square boolean mask."""
    path = LOGOS / f"{name}.png"
    if not path.exists():
        raise SystemExit(f"Missing logo PNG: {path}")
    with Image.open(path) as img:
        alpha = img.convert("RGBA").getchannel("A")
        bbox = alpha.getbbox()
        if not bbox:
            raise ValueError(f"{path} has no visible pixels")
        cropped = alpha.crop(bbox)
        max_dim = int(size * 0.86)
        cropped.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        canvas = Image.new("L", (size, size), 0)
        canvas.paste(cropped, ((size - cropped.width) // 2, (size - cropped.height) // 2))
        return np.asarray(canvas) > 127


def sample_uniform_points(mask: np.ndarray, count: int) -> np.ndarray:
    """Pick `count` evenly spaced points inside a boolean mask mapped to VISUAL.MAP."""
    size = mask.shape[0]
    # Binary-search the largest grid step that still produces at least `count` points
    lo, hi = 1, 24
    best_step = 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if np.count_nonzero(mask[::mid, ::mid]) >= count:
            best_step = mid
            lo = mid + 1
        else:
            hi = mid - 1

    ys, xs = np.where(mask[::best_step, ::best_step])
    ys = ys * best_step
    xs = xs * best_step

    # Uniformly subsample if grid gave slightly more than `count`
    order = np.lexsort((xs, ys))
    xs, ys = xs[order], ys[order]
    if len(xs) > count:
        idx = np.linspace(0, len(xs) - 1, count, dtype=int)
        xs, ys = xs[idx], ys[idx]

    # Map [0..size] centered at (VIEW_CX, VIEW_CY) spanning VIEW_SIZE
    scale = VIEW_SIZE / float(size)
    ox = VIEW_CX - VIEW_SIZE / 2.0
    oy = VIEW_CY - VIEW_SIZE / 2.0
    pts = np.column_stack((ox + xs * scale, oy + ys * scale))
    return np.rint(pts).astype(int)


def transport(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Reorder target points via minimum-cost assignment from source points."""
    cost = cdist(source.astype(np.float64), target.astype(np.float64), metric="sqeuclidean")
    rows, cols = linear_sum_assignment(cost)
    ordered = np.empty_like(target)
    ordered[rows] = target[cols]
    return ordered


def time_num(value: float) -> str:
    return f"{value:.4f}".rstrip("0").rstrip(".")


def build_sequence_points() -> list[np.ndarray]:
    """Sample all 5 figures uniformly and align them in a continuous transport chain."""
    raw: list[np.ndarray] = []
    for name in SEQUENCE:
        mask = build_al_mask() if name == "al" else load_logo_mask(name)
        raw.append(sample_uniform_points(mask, PARTICLE_COUNT))

    aligned = [raw[0]]
    for i in range(1, len(raw)):
        aligned.append(transport(aligned[-1], raw[i]))
    return aligned


def label_opacity_values(index: int, loop_seconds: float) -> tuple[str, str]:
    """Build SMIL keyTimes/values so figure label shows during its 2 s hold only."""
    t0 = index * (HOLD_SECONDS + TRANSITION_SECONDS)
    t1 = t0 + HOLD_SECONDS
    fade = 0.2

    if index == 0:
        # Starts visible at t=0, stays on through 2s, fades out, fades back in at end
        times = [0.0, t1, t1 + fade, loop_seconds - fade, loop_seconds]
        vals = ["1", "1", "0", "0", "1"]
    else:
        times = [0.0, t0 - fade, t0, t1, t1 + fade, loop_seconds]
        vals = ["0", "0", "1", "1", "0", "0"]

    kt = ";".join(time_num(t / loop_seconds) for t in times)
    vv = ";".join(vals)
    return kt, vv


def render_svg(theme_name: str, aligned: list[np.ndarray]) -> str:
    t = THEMES[theme_name]
    mono = 'font-family="ui-monospace,SFMono-Regular,Consolas,monospace"'

    # Build 11 keyframes over 15 s: [hold, morph] * 5, closing back on figure 0
    times: list[float] = [0.0]
    frames: list[np.ndarray] = [aligned[0]]
    splines: list[str] = []
    for i in range(len(SEQUENCE)):
        next_idx = (i + 1) % len(SEQUENCE)
        times.append(times[-1] + HOLD_SECONDS)
        frames.append(aligned[i])
        splines.append("0 0 1 1")

        times.append(times[-1] + TRANSITION_SECONDS)
        frames.append(aligned[next_idx])
        splines.append(".42 0 .58 1")

    loop_seconds = times[-1]
    dur = time_num(loop_seconds)
    key_times = ";".join(time_num(v / loop_seconds) for v in times)
    key_splines = ";".join(splines)

    total_bytes = sum(len(k) + len(v) + 4 for _, k, v in YAML_ROWS)
    line_count = len(YAML_ROWS)

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" role="img" aria-labelledby="title-{theme_name} desc-{theme_name}">',
        f'<title id="title-{theme_name}">Angelo López — Live System Profile</title>',
        f'<desc id="desc-{theme_name}">Animated Vim profile.yml editor with 600 particles morphing continuously through Python, Linux, Docker, AWS, and AL.</desc>',
        "<defs>",
        f'<filter id="shadow-{theme_name}" x="-20%" y="-20%" width="140%" height="150%">'
        f'<feDropShadow dx="0" dy="12" stdDeviation="16" flood-color="{t["shadow"]}" flood-opacity=".28"/></filter>',
        f'<pattern id="grid-{theme_name}" width="24" height="24" patternUnits="userSpaceOnUse">'
        f'<path d="M24 0L0 0 0 24" fill="none" stroke="{t["line"]}" stroke-width="0.6" opacity="0.45"/></pattern>',
        '<clipPath id="visualClip"><rect x="49" y="124" width="390" height="414" rx="3"/></clipPath>',
        "</defs>",
        # Outer window frame
        f'<rect width="{W}" height="{H}" rx="18" fill="{t["bg"]}"/>',
        f'<rect x="13" y="13" width="1154" height="584" rx="13" fill="{t["panel"]}" '
        f'stroke="{t["border"]}" stroke-width="1.2" filter="url(#shadow-{theme_name})"/>',
        f'<path d="M13 62H1167" stroke="{t["line"]}"/>',
        '<circle cx="38" cy="38" r="6" fill="#FF5F57"/>'
        '<circle cx="59" cy="38" r="6" fill="#FEBC2E"/>'
        '<circle cx="80" cy="38" r="6" fill="#10B981"/>',
        f'<text x="590" y="43" text-anchor="middle" fill="{t["muted"]}" {mono} font-size="13" letter-spacing=".4">vim profile.yml</text>',
        f'<text x="1142" y="43" text-anchor="end" fill="{t["accent"]}" {mono} font-size="11.5" font-weight="600">● NOC</text>',
        # Left VISUAL.MAP frame
        f'<rect x="35" y="88" width="418" height="472" rx="6" fill="{t["panel2"]}" stroke="{t["line"]}"/>',
        f'<rect x="49" y="124" width="390" height="414" rx="3" fill="url(#grid-{theme_name})"/>',
        f'<path d="M35 124H453" stroke="{t["line"]}"/>',
        f'<text x="49" y="111" fill="{t["chrome"]}" {mono} font-size="13" font-weight="700" letter-spacing="1.2">VISUAL.MAP</text>',
        f'<text x="438" y="111" text-anchor="end" fill="{t["muted"]}" {mono} font-size="11">AL · PARTICLE MESH</text>',
        # Corner crosshairs
        f'<path d="M49 141h12M49 141v12M439 141h-12M439 141v12M49 538h12M49 538v-12'
        f'M439 538h-12M439 538v-12" fill="none" stroke="{t["accent"]}" stroke-width="1.3" opacity=".7"/>',
        # Single unified layer of 600 reused particles
        f'<g clip-path="url(#visualClip)">',
        f'<g fill="{t["bright"]}">',
    ]

    for i in range(PARTICLE_COUNT):
        vals = ";".join(f"{f[i, 0]} {f[i, 1]}" for f in frames)
        parts.append(
            f'<circle r="1.8">'
            f'<animateTransform attributeName="transform" type="translate" '
            f'dur="{dur}s" repeatCount="indefinite" calcMode="spline" '
            f'keyTimes="{key_times}" keySplines="{key_splines}" values="{vals}"/>'
            f'</circle>'
        )

    parts.append("</g>")

    # Figure name displayed cleanly below the morphing silhouette
    for idx, name in enumerate(SEQUENCE):
        kt, vv = label_opacity_values(idx, loop_seconds)
        init_op = "1" if idx == 0 else "0"
        parts.append(
            f'<text x="244" y="514" text-anchor="middle" fill="{t["chrome"]}" {mono} '
            f'font-size="13" font-weight="700" letter-spacing="1.8" opacity="{init_op}">'
            f'{LABELS[name]}'
            f'<animate attributeName="opacity" dur="{dur}s" repeatCount="indefinite" '
            f'keyTimes="{kt}" values="{vv}"/></text>'
        )

    parts.extend(
        [
            "</g>",
            # Bottom left frame telemetry
            f'<text x="58" y="551" fill="{t["muted"]}" {mono} font-size="10">'
            f'PTS {PARTICLE_COUNT:05d} · PYTHON → LINUX → DOCKER → AWS → AL</text>',
            # Right Vim YAML panel (preserved unchanged)
            f'<rect x="474" y="88" width="672" height="472" rx="6" fill="{t["panel2"]}" stroke="{t["line"]}"/>',
            f'<path d="M474 124H1146" stroke="{t["line"]}"/>',
            f'<text x="490" y="111" fill="{t["chrome"]}" {mono} font-size="13" font-weight="700" letter-spacing=".5">profile.yml</text>',
            f'<text x="582" y="111" fill="{t["muted"]}" {mono} font-size="11">[YAML]</text>',
            f'<rect x="960" y="94" width="170" height="24" rx="12" fill="{t["accent"]}" fill-opacity=".14" stroke="{t["accent"]}" stroke-opacity=".8"/>',
            f'<text x="1045" y="111" text-anchor="middle" fill="{t["chrome"]}" {mono} font-size="11.5" font-weight="700">@angelol2003l-glitch</text>',
        ]
    )

    row_y = 148.0
    for idx, (indent, key, value) in enumerate(YAML_ROWS, 1):
        line_num = f"{idx:2d}"
        if indent == 0:
            content = f'<tspan fill="{t["chrome"]}" font-weight="700">{html.escape(key)}:</tspan>'
            text_x = 524.0
        else:
            content = (
                f'<tspan fill="{t["accent"]}">{html.escape(key)}: </tspan>'
                f'<tspan fill="{t["text"]}">{html.escape(value)}</tspan>'
            )
            text_x = 542.0

        parts.extend(
            [
                f'<text x="506" y="{row_y:.1f}" text-anchor="end" fill="{t["muted"]}" opacity=".45" {mono} font-size="13">{line_num}</text>',
                f'<text x="{text_x:.1f}" y="{row_y:.1f}" {mono} font-size="13">{content}</text>',
            ]
        )
        row_y += 21.5

    parts.extend(
        [
            f'<text x="524" y="514" fill="{t["muted"]}" {mono} font-size="10.8"># * en aprendizaje activo</text>',
            f'<path d="M474 526H1146" stroke="{t["line"]}"/>',
            f'<path d="M475 527h670v27a5 5 0 0 1-5 5h-660a5 5 0 0 1-5-5z" fill="{t["panel"]}"/>',
            f'<rect x="485" y="533" width="72" height="20" rx="3" fill="{t["accent"]}"/>',
            f'<text x="521" y="547" text-anchor="middle" fill="{t["pill_text"]}" {mono} font-size="11" font-weight="700">NORMAL</text>',
            f'<text x="569" y="547" fill="{t["text"]}" {mono} font-size="12" font-weight="600">profile.yml</text>',
            f'<text x="665" y="547" fill="{t["muted"]}" {mono} font-size="11">[utf-8]</text>',
            f'<text x="1134" y="547" text-anchor="end" fill="{t["muted"]}" {mono} font-size="11">{line_count}L, {total_bytes}B  100%  {line_count}:1</text>',
            "</svg>",
        ]
    )
    return "".join(parts)


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    aligned = build_sequence_points()
    for theme in THEMES:
        svg = render_svg(theme, aligned)
        output = ASSETS / f"banner-{theme}.svg"
        output.write_text(svg, encoding="utf-8")
        byte_size = output.stat().st_size
        print(
            f"{output.relative_to(ROOT)}: {byte_size:,} bytes "
            f"({byte_size / 1024:.1f} KiB), {PARTICLE_COUNT} reused particles"
        )
    print(f"sequence: {' -> '.join(LABELS[s] for s in SEQUENCE)} -> {LABELS[SEQUENCE[0]]} (15s loop)")


if __name__ == "__main__":
    main()
