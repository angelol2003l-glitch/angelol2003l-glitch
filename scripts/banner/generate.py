#!/usr/bin/env python3
"""Generate animated Graphite + Emerald NOC GitHub profile hero banners.

Run from the repository root:
    uv run --with numpy --with pillow --with scipy python scripts/banner/generate.py
or after installing scripts/banner/requirements.txt:
    python scripts/banner/generate.py

No portrait photo is required: the left VISUAL.MAP panel starts from Angelo's
geometric AL monogram (from angelolopez.dev) and morphs via optimal transport
into Linux, Docker, AWS, and Python particle silhouettes.
"""

from __future__ import annotations

import html
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets"
LOGOS = Path(__file__).resolve().parent / "logos"

W, H = 1180, 610
INTRO_SECONDS = 2.6
TRANSITION_SECONDS = 1.2
LOGO_HOLD_SECONDS = 3.2
TRAVELLER_COUNT = 600
HOLD_PARTICLE_COUNT = 1_600
SEED = 202612
LOGO_SUFFIXES = {".png", ".webp"}
PREFERRED_LOGO_ORDER = ("linux", "docker", "aws", "python")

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


def edge_connected(mask: np.ndarray) -> np.ndarray:
    """Return true values in ``mask`` that connect to an image edge."""
    connected = np.zeros(mask.shape, dtype=bool)
    queue: deque[tuple[int, int]] = deque()
    height, width = mask.shape
    for x in range(width):
        queue.extend(((0, x), (height - 1, x)))
    for y in range(height):
        queue.extend(((y, 0), (y, width - 1)))
    while queue:
        y, x = queue.popleft()
        if connected[y, x] or not mask[y, x]:
            continue
        connected[y, x] = True
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= ny < height and 0 <= nx < width:
                queue.append((ny, nx))
    return connected


def normalize_logo(image: Image.Image) -> Image.Image:
    """Centre an icon on a 400x400 transparent canvas."""
    icon = image.convert("RGBA")
    alpha = icon.getchannel("A")
    if alpha.getextrema() == (255, 255):
        gray = np.asarray(ImageOps.grayscale(icon))
        background = edge_connected(gray >= 220)
        visible = ~background
        visible = (
            np.asarray(
                Image.fromarray((visible * 255).astype("uint8")).filter(
                    ImageFilter.MaxFilter(3)
                )
            )
            > 0
        )
        exterior = edge_connected(~visible)
        icon.putalpha(Image.fromarray(np.where(exterior, 0, 255).astype("uint8")))
    bbox = icon.getchannel("A").getbbox()
    if bbox is None:
        raise ValueError("icon has no visible pixels")
    icon = icon.crop(bbox)
    icon.thumbnail((320, 320), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (400, 400), (0, 0, 0, 0))
    offset = ((400 - icon.width) // 2, (400 - icon.height) // 2)
    canvas.alpha_composite(icon, offset)
    return canvas


def load_logo_files() -> dict[str, Image.Image]:
    """Load PNG and WebP silhouettes supplied in scripts/banner/logos."""
    loaded: dict[str, Image.Image] = {}
    for path in sorted(LOGOS.iterdir()):
        if not path.is_file() or path.suffix.lower() not in LOGO_SUFFIXES:
            continue
        name = path.stem.lower()
        with Image.open(path) as image:
            loaded[name] = normalize_logo(image)
    return loaded


def make_logos() -> dict[str, Image.Image]:
    """Load logo silhouettes in a stable animation order."""
    LOGOS.mkdir(parents=True, exist_ok=True)
    logos = load_logo_files()
    if not logos:
        raise SystemExit(f"No PNG or WebP icons found in {LOGOS.relative_to(ROOT)}")
    ordered_names = [name for name in PREFERRED_LOGO_ORDER if name in logos]
    ordered_names.extend(name for name in sorted(logos) if name not in ordered_names)
    return {name: logos[name] for name in ordered_names}


def draw_thick_polyline(
    draw: ImageDraw.ImageDraw,
    pts: list[tuple[float, float]],
    width: int,
    fill: int = 255,
) -> None:
    """Draw a clean mitered/bevel-style polyline with round joint caps."""
    draw.line(pts, fill=fill, width=width, joint="curve")
    r = width / 2.0
    for x, y in pts:
        draw.ellipse((x - r, y - r, x + r, y + r), fill=fill)


def monogram_points(rng: np.random.Generator) -> np.ndarray:
    """Build crisp dot-matrix points from Angelo's exact AL monogram SVG paths.

    Original angelolopez.dev monogram (viewBox 0 0 112 80):
        M5 73 35 7h10l29 66M19 47h42M80 7v66h27   (stroke-width 8, bevel)
    """
    cw, ch = 300, 340
    mask = Image.new("L", (cw, ch), 0)
    draw = ImageDraw.Draw(mask)

    # Scale to sit boldly centered in the 300x340 frame.
    scale = 2.46
    ox = (cw - 112 * scale) / 2.0
    oy = (ch - 80 * scale) / 2.0 - 8.0

    def tx(x: float, y: float) -> tuple[float, float]:
        return (ox + x * scale, oy + y * scale)

    stroke = round(9.4 * scale)

    # Exact strokes of the AL monogram
    draw_thick_polyline(draw, [tx(5, 73), tx(35, 7), tx(45, 7), tx(74, 73)], stroke)
    draw_thick_polyline(draw, [tx(19, 47), tx(61, 47)], round(stroke * 0.92))
    draw_thick_polyline(draw, [tx(80, 7), tx(80, 73), tx(107, 73)], stroke)

    # Subtle framing rule under the monogram + crisp corner registration nodes
    rule_y = int(oy + 88 * scale)
    draw.rectangle((26, rule_y, cw - 26, rule_y + 3), fill=255)
    # Subtle outer broken technical ring / ticks for visual balance in the tall frame
    cx, cy = cw // 2, int(oy + 40 * scale)
    for angle_deg in range(0, 360, 12):
        rad = np.deg2rad(angle_deg)
        # Skip tight horizontal bands so monogram stays cleanly isolated
        px = int(round(cx + np.cos(rad) * 141))
        py = int(round(cy + np.sin(rad) * 141))
        if 8 <= px < cw - 8 and 8 <= py < ch - 8:
            draw.ellipse((px - 1, py - 1, px + 1, py + 1), fill=255)

    arr = np.asarray(mask)

    # Crisp structured halftone lattice (step 3px) keeps the 1-bit aesthetic sharp
    # while staying compact in SVG payload (< 450 KB).
    ys, xs = np.where(arr > 127)
    grid_mask = ((xs % 3 == 0) & (ys % 3 == 0))
    gx, gy = xs[grid_mask], ys[grid_mask]
    # Add dense edge contour points so the AL stroke bevels look razor-sharp
    # offset coordinates to map 300x340 canvas centered inside clip (49..439, 124..538)
    frame_ox, frame_oy = 94.0, 161.0
    points = np.column_stack((frame_ox + gx, frame_oy + gy)).astype(np.float32)

    target_cap = 2600
    if len(points) > target_cap:
        points = points[rng.choice(len(points), target_cap, replace=False)]
    return points


def logo_silhouette_points(image: Image.Image) -> np.ndarray:
    """Return visible logo pixel coordinates mapped into the VISUAL.MAP frame."""
    alpha = np.asarray(image.getchannel("A"))
    ys, xs = np.where(alpha > 127)
    # Map 400x400 canvas into the center of clip (49..439, 124..538) -> center (244, 331)
    # Scaled to 284x284 inside the 390x414 viewport.
    return np.column_stack((102.0 + xs * 0.71, 189.0 + ys * 0.71)).astype(np.float32)


def sample_logo_points(
    image: Image.Image, rng: np.random.Generator, count: int
) -> np.ndarray:
    """Sample a well-distributed dot cloud from a logo silhouette."""
    alpha = np.asarray(image.getchannel("A"))
    ys, xs = np.where(alpha > 127)
    if not len(xs):
        raise ValueError("icon has no visible pixels")
    # Mild grid preference keeps silhouettes evenly filled and sharp
    grid_mask = (xs % 2 == 0) & (ys % 2 == 0)
    if np.count_nonzero(grid_mask) >= count:
        xs, ys = xs[grid_mask], ys[grid_mask]
    pts = np.column_stack((102.0 + xs * 0.71, 189.0 + ys * 0.71)).astype(np.float32)
    chosen = rng.choice(len(pts), count, replace=len(pts) < count)
    return pts[chosen]


def transport(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Order target points by minimum-cost assignment from source points."""
    rows, cols = linear_sum_assignment(cdist(source, target, metric="sqeuclidean"))
    ordered = np.empty_like(target)
    ordered[rows] = target[cols]
    return ordered


def num(value: float) -> str:
    return f"{value:.1f}".rstrip("0").rstrip(".")


def time_num(value: float) -> str:
    return f"{value:.4f}".rstrip("0").rstrip(".")


def particle_path(points: np.ndarray, size: float = 1.6) -> str:
    """Render independent square particles as one compact SVG path."""
    integer = np.rint(points).astype(int)
    unique = sorted({(int(x), int(y)) for x, y in integer}, key=lambda p: (p[1], p[0]))
    if size <= 1.01:
        return "".join(f"M{x} {y}h1" for x, y in unique)
    s = num(size)
    return "".join(f"M{x} {y}h{s}" for x, y in unique)


def animate_values(points: list[np.ndarray], index: int) -> str:
    return ";".join(f"{num(p[index, 0])} {num(p[index, 1])}" for p in points)


def render_svg(
    theme_name: str,
    base_points: np.ndarray,
    logo_points: dict[str, np.ndarray],
    logo_hold_particles: dict[str, np.ndarray],
    rng: np.random.Generator,
) -> str:
    t = THEMES[theme_name]
    n = min(TRAVELLER_COUNT, len(base_points))
    source = base_points[rng.choice(len(base_points), n, replace=False)]

    targets: list[np.ndarray] = []
    current = source
    for _, pts in logo_points.items():
        current = transport(current, pts[:n])
        targets.append(current)

    # Timeline: AL monogram hold -> (morph -> logo hold) * K -> morph back to AL
    times = [0.0, 2.6]
    frames = [source, source]
    for target in targets:
        times.extend(
            (
                times[-1] + TRANSITION_SECONDS,
                times[-1] + TRANSITION_SECONDS + LOGO_HOLD_SECONDS,
            )
        )
        frames.extend((target, target))
    times.append(times[-1] + TRANSITION_SECONDS)
    frames.append(source)

    loop_seconds = times[-1]
    loop_duration = time_num(loop_seconds)
    key_times = ";".join(time_num(v / loop_seconds) for v in times)
    opacity_values = ";".join(["0", "0"] + ["1"] * (len(frames) - 3) + ["0"])

    # Base AL monogram fades out cleanly while morphing through logos, then back in
    base_opacity_seq = ["0.95", "0.95"] + ["0"] * (len(frames) - 3) + ["0.95"]
    base_opacity_values = ";".join(base_opacity_seq)

    mono = 'font-family="ui-monospace,SFMono-Regular,Consolas,monospace"'
    total_bytes = sum(len(k) + len(v) + 4 for _, k, v in YAML_ROWS)
    line_count = len(YAML_ROWS)

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}" role="img" aria-labelledby="title-{theme_name} desc-{theme_name}">',
        f'<title id="title-{theme_name}">Angelo López — Live System Profile</title>',
        f'<desc id="desc-{theme_name}">Animated Vim profile.yml editor with AL monogram particle morphing into Linux, Docker, AWS, and Python silhouettes.</desc>',
        "<defs>",
        f'<filter id="shadow-{theme_name}" x="-20%" y="-20%" width="140%" height="150%">'
        f'<feDropShadow dx="0" dy="12" stdDeviation="16" flood-color="{t["shadow"]}" flood-opacity=".28"/></filter>',
        f'<linearGradient id="accent-{theme_name}" x1="0" y1="0" x2="1" y2="1">'
        f'<stop offset="0%" stop-color="{t["bright"]}"/>'
        f'<stop offset="100%" stop-color="{t["accent"]}"/></linearGradient>',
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
        '<g clip-path="url(#visualClip)" shape-rendering="crispEdges">',
        '<g opacity="1">',
    ]

    # Dense AL monogram layer split in subtle bands for crisp drift out/in
    first_centroid = targets[0].mean(axis=0)
    band_ids = rng.integers(0, 32, size=len(base_points))
    noise = rng.normal(0, 4.5, size=(32, 2))
    for band in range(32):
        pts = base_points[band_ids == band]
        if not len(pts):
            continue
        centroid = pts.mean(axis=0)
        delta = (first_centroid - centroid) * 0.22 + noise[band]
        drift_pos = ["0 0", "0 0", f"{num(delta[0])} {num(delta[1])}", f"{num(delta[0])} {num(delta[1])}"]
        drift_pos.extend(["0 0"] * (len(frames) - len(drift_pos)))
        d = particle_path(pts, size=1.8)
        parts.append(
            f'<path d="{d}" fill="none" stroke="{t["bright"]}" stroke-width="1.8" opacity=".95">'
            f'<animateTransform attributeName="transform" type="translate" begin="{INTRO_SECONDS}s" '
            f'dur="{loop_duration}s" repeatCount="indefinite" calcMode="linear" '
            f'keyTimes="{key_times}" values="{";".join(drift_pos)}"/>'
            f'<animate attributeName="opacity" begin="{INTRO_SECONDS}s" dur="{loop_duration}s" '
            f'repeatCount="indefinite" keyTimes="{key_times}" '
            f'values="{base_opacity_values}"/></path>'
        )

    # Optimal-transport travellers
    for i in range(n):
        positions = animate_values(frames, i)
        parts.append(
            f'<path d="M-.85-.85h1.7v1.7h-1.7z" fill="{t["bright"]}">'
            f'<animateTransform attributeName="transform" type="translate" begin="{INTRO_SECONDS}s" '
            f'dur="{loop_duration}s" repeatCount="indefinite" calcMode="linear" '
            f'keyTimes="{key_times}" values="{positions}"/>'
            f'<animate attributeName="opacity" begin="{INTRO_SECONDS}s" dur="{loop_duration}s" '
            f'repeatCount="indefinite" keyTimes="{key_times}" '
            f'values="{opacity_values}"/></path>'
        )

    # Denser hold clouds during each logo hold
    for index, (name, particles) in enumerate(logo_hold_particles.items()):
        visible = ["0"] * len(frames)
        visible[index * 2 + 2] = ".88"
        visible[index * 2 + 3] = ".88"
        label_y = 516
        parts.append(
            f'<g opacity="0">'
            f'<path d="{particle_path(particles, size=1.6)}" fill="none" stroke="{t["accent"]}" stroke-width="1.6"/>'
            f'<text x="244" y="{label_y}" text-anchor="middle" fill="{t["chrome"]}" {mono} font-size="11.5" font-weight="700" letter-spacing="2.2">{name.upper()}</text>'
            f'<animate attributeName="opacity" begin="{INTRO_SECONDS}s" dur="{loop_duration}s" '
            f'repeatCount="indefinite" calcMode="linear" keyTimes="{key_times}" '
            f'values="{";".join(visible)}"/></g>'
        )

    # AL caption during AL hold
    al_label_op = ["0.85", "0.85"] + ["0"] * (len(frames) - 3) + ["0.85"]
    parts.append(
        f'<text x="244" y="516" text-anchor="middle" fill="{t["chrome"]}" {mono} font-size="11.5" font-weight="700" letter-spacing="2.2" opacity="0.85">'
        f'AL · MONOGRAM'
        f'<animate attributeName="opacity" begin="{INTRO_SECONDS}s" dur="{loop_duration}s" '
        f'repeatCount="indefinite" keyTimes="{key_times}" values="{";".join(al_label_op)}"/></text>'
    )
    parts.append("</g>")

    # Brief scattered intro fade-in
    intro_ids = rng.integers(0, 24, size=len(base_points))
    order = rng.permutation(24)
    starts = np.empty(24)
    starts[order] = np.linspace(0.05, 0.9, 24)
    for group in range(24):
        pts = base_points[intro_ids == group]
        if not len(pts):
            continue
        dx, dy = rng.normal(0, 42, 2)
        b = time_num(float(starts[group]))
        parts.append(
            f'<path d="{particle_path(pts, size=1.6)}" fill="none" stroke="{t["chrome"]}" stroke-width="1.6" opacity="0">'
            f'<animateTransform attributeName="transform" type="translate" begin="{b}s" dur="1.15s" '
            f'values="{num(dx)} {num(dy)};0 0" calcMode="spline" keyTimes="0;1" keySplines="0.22 1 0.36 1" fill="freeze"/>'
            f'<animate attributeName="opacity" begin="{b}s" dur="0.25s" values="0;0.9" fill="freeze"/>'
            f'<animate attributeName="opacity" begin="{time_num(INTRO_SECONDS - 0.15)}s" dur="0.15s" values="0.9;0" fill="freeze"/>'
            "</path>"
        )

    parts.extend(
        [
            "</g>",
            # Bottom left frame telemetry
            f'<text x="58" y="551" fill="{t["muted"]}" {mono} font-size="10">'
            f'PTS {len(base_points):05d} · AL → LINUX · DOCKER · AWS · PYTHON</text>',
            # Right Vim YAML panel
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
                f'<text x="506" y="{num(row_y)}" text-anchor="end" fill="{t["muted"]}" opacity=".45" {mono} font-size="13">{line_num}</text>',
                f'<text x="{num(text_x)}" y="{num(row_y)}" {mono} font-size="13">{content}</text>',
            ]
        )
        row_y += 21.5

    # Footnote inside Vim buffer for * learning marker
    parts.append(
        f'<text x="524" y="514" fill="{t["muted"]}" {mono} font-size="10.8"># * en aprendizaje activo</text>'
    )

    # Vim status line at bottom
    parts.extend(
        [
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
    logos = make_logos()

    for index, theme in enumerate(THEMES):
        rng_base = np.random.default_rng(SEED + index)
        base_points = monogram_points(rng_base)

        rng = np.random.default_rng(SEED + 100 + index)
        sampled = {
            name: sample_logo_points(image, rng, TRAVELLER_COUNT)
            for name, image in logos.items()
        }
        hold_particles = {
            name: sample_logo_points(image, rng, HOLD_PARTICLE_COUNT)
            for name, image in logos.items()
        }
        svg = render_svg(theme, base_points, sampled, hold_particles, rng)
        output = ASSETS / f"banner-{theme}.svg"
        output.write_text(svg, encoding="utf-8")
        byte_size = output.stat().st_size
        print(
            f"{output.relative_to(ROOT)}: {byte_size:,} bytes "
            f"({byte_size / 1024:.1f} KiB), {len(base_points):,} AL dots, "
            f"{TRAVELLER_COUNT} travellers"
        )

    print(f"animation sequence: AL -> {' -> '.join(logos)} -> AL")


if __name__ == "__main__":
    main()
