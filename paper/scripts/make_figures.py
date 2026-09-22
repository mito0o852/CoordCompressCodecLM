from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "paper" / "figures"


def svg_page(width: int, height: int, body: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}">\n'
        '<rect width="100%" height="100%" fill="#ffffff"/>\n'
        '<style>text{font-family:Arial,Helvetica,sans-serif;fill:#1b1b1f}'
        '.title{font-size:22px;font-weight:700}.label{font-size:13px}'
        '.small{font-size:11px}.axis{stroke:#333;stroke-width:1.2}'
        '.grid{stroke:#ddd;stroke-width:1}.blue{fill:#3267d6}.green{fill:#218c5a}'
        '.red{fill:#b43d3d}.muted{fill:#666}.box{fill:#f8f9fb;stroke:#333;stroke-width:1.4}'
        '</style>\n'
        f"{body}\n</svg>\n"
    )


def write_svg(name: str, width: int, height: int, body: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(svg_page(width, height, body), encoding="utf-8")


def method_pipeline() -> None:
    boxes = [
        (40, 100, "Text"),
        (190, 100, "BPE IDs"),
        (340, 100, "Coordinate\\nfolding"),
        (520, 100, "Coord LM"),
        (670, 100, "Expansion"),
        (820, 100, "Text"),
    ]
    body = ['<text x="40" y="45" class="title">Lossless coordinate-token pipeline</text>']
    for x, y, label in boxes:
        body.append(f'<rect x="{x}" y="{y}" width="110" height="64" rx="6" class="box"/>')
        lines = label.split("\\n")
        for i, line in enumerate(lines):
            body.append(f'<text x="{x + 55}" y="{y + 31 + 16 * i}" text-anchor="middle" class="label">{line}</text>')
    for x in [150, 300, 450, 630, 780]:
        body.append(f'<line x1="{x}" y1="132" x2="{x + 35}" y2="132" stroke="#333" stroke-width="1.8"/>')
        body.append(f'<polygon points="{x+35},132 {x+26},127 {x+26},137" fill="#333"/>')
    body.append('<text x="340" y="210" class="small muted">Coordinate rules store exact inverse expansions; no text is discarded.</text>')
    write_svg("method_pipeline.svg", 970, 260, "\n".join(body))


def coordinate_tree() -> None:
    body = ['<text x="40" y="45" class="title">Recursive coordinate expansion</text>']
    nodes = [
        (280, 80, "C8192"),
        (170, 160, "C4096"),
        (390, 160, "C4096"),
        (110, 240, "81"),
        (230, 240, "19"),
        (330, 240, "81"),
        (450, 240, "19"),
    ]
    edges = [(280, 110, 170, 160), (280, 110, 390, 160), (170, 190, 110, 240), (170, 190, 230, 240), (390, 190, 330, 240), (390, 190, 450, 240)]
    for x1, y1, x2, y2 in edges:
        body.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#555" stroke-width="1.5"/>')
    for x, y, text in nodes:
        body.append(f'<circle cx="{x}" cy="{y}" r="32" fill="#f8f9fb" stroke="#333" stroke-width="1.3"/>')
        body.append(f'<text x="{x}" y="{y+5}" text-anchor="middle" class="label">{text}</text>')
    body.append('<text x="40" y="330" class="small muted">Every leaf is an original BPE token ID, so expansion recovers the baseline token stream exactly.</text>')
    write_svg("coordinate_tree.svg", 600, 370, "\n".join(body))


def read_run_ledger() -> list[dict[str, str]]:
    with (ROOT / "Obsidian" / "data" / "run_ledger.csv").open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def compression_frontier() -> None:
    rows = []
    for row in read_run_ledger():
        if row["corpus"] == "TinyStories 100k" and row["representation"] == "coordinate" and "20k" in row["run"]:
            rows.append((row["coordinate_setting"], float(row["tokens_saved_percent"]), float(row["bpb"])))
        if row["run"] == "tinystories_100k_coordinate_140m_l2_16k_10k":
            rows.append((row["coordinate_setting"], float(row["tokens_saved_percent"]), float(row["bpb"])))
    rows.sort(key=lambda item: item[1])
    w, h = 720, 430
    left, top, plot_w, plot_h = 80, 70, 560, 280
    x_min, x_max = 30, 55
    y_min, y_max = 0.85, 1.30

    def sx(x: float) -> float:
        return left + (x - x_min) / (x_max - x_min) * plot_w

    def sy(y: float) -> float:
        return top + plot_h - (y - y_min) / (y_max - y_min) * plot_h

    body = ['<text x="40" y="38" class="title">Compression-quality frontier</text>']
    for tick in [0.9, 1.0, 1.1, 1.2, 1.3]:
        y = sy(tick)
        body.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left+plot_w}" y2="{y:.1f}" class="grid"/>')
        body.append(f'<text x="{left-12}" y="{y+4:.1f}" text-anchor="end" class="small">{tick:.1f}</text>')
    body.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" class="axis"/>')
    body.append(f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" class="axis"/>')
    for label, saved, bpb in rows:
        x, y = sx(saved), sy(bpb)
        fill = "#218c5a" if "1k" in label else "#b43d3d"
        body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="{fill}"/>')
        body.append(f'<text x="{x+10:.1f}" y="{y-8:.1f}" class="small">{label}: {bpb:.3f}</text>')
    body.append(f'<text x="{left+plot_w/2}" y="{h-35}" text-anchor="middle" class="label">validation tokens saved (%)</text>')
    body.append(f'<text x="20" y="{top+plot_h/2}" transform="rotate(-90 20,{top+plot_h/2})" text-anchor="middle" class="label">BPB</text>')
    write_svg("compression_frontier.svg", w, h, "\n".join(body))


def seed_replication() -> None:
    with (ROOT / "Obsidian" / "data" / "seed_replication_100k_l2_1k.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    w, h = 720, 420
    left, top, plot_w, plot_h = 90, 70, 540, 260
    y_min, y_max = 0.905, 0.925

    def sy(y: float) -> float:
        return top + plot_h - (y - y_min) / (y_max - y_min) * plot_h

    body = ['<text x="40" y="38" class="title">TinyStories 100k seed replication</text>']
    for tick in [0.905, 0.910, 0.915, 0.920, 0.925]:
        y = sy(tick)
        body.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left+plot_w}" y2="{y:.1f}" class="grid"/>')
        body.append(f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" class="small">{tick:.3f}</text>')
    body.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" class="axis"/>')
    body.append(f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" class="axis"/>')
    group_w = plot_w / len(rows)
    bar_w = 34
    for i, row in enumerate(rows):
        cx = left + group_w * (i + 0.5)
        base = float(row["baseline_bpb"])
        coord = float(row["coordinate_bpb"])
        for offset, value, color, name in [(-22, base, "#3267d6", "base"), (22, coord, "#218c5a", "coord")]:
            y = sy(value)
            body.append(f'<rect x="{cx+offset-bar_w/2:.1f}" y="{y:.1f}" width="{bar_w}" height="{top+plot_h-y:.1f}" fill="{color}"/>')
            body.append(f'<text x="{cx+offset:.1f}" y="{y-6:.1f}" text-anchor="middle" class="small">{value:.3f}</text>')
        body.append(f'<text x="{cx:.1f}" y="{top+plot_h+22}" text-anchor="middle" class="label">seed {row["seed"]}</text>')
    body.append('<rect x="510" y="52" width="13" height="13" fill="#3267d6"/><text x="530" y="63" class="small">baseline</text>')
    body.append('<rect x="510" y="72" width="13" height="13" fill="#218c5a"/><text x="530" y="83" class="small">coordinate L2 1k</text>')
    body.append(f'<text x="25" y="{top+plot_h/2}" transform="rotate(-90 25,{top+plot_h/2})" text-anchor="middle" class="label">BPB</text>')
    write_svg("seed_replication.svg", w, h, "\n".join(body))


def time_thresholds() -> None:
    thresholds = [
        ("1.20", 317, 390),
        ("1.10", 525, 619),
        ("1.00", 990, 1019),
        ("0.95", 1289, 1360),
        ("0.922", 1663, 1650),
    ]
    w, h = 760, 420
    left, top, plot_w, plot_h = 95, 70, 570, 260
    max_t = 1800
    body = ['<text x="40" y="38" class="title">Time-to-BPB-threshold summary</text>']
    body.append(f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" class="axis"/>')
    body.append(f'<line x1="{left}" y1="{top+plot_h}" x2="{left+plot_w}" y2="{top+plot_h}" class="axis"/>')
    for tick in [0, 450, 900, 1350, 1800]:
        x = left + tick / max_t * plot_w
        body.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top+plot_h}" class="grid"/>')
        body.append(f'<text x="{x:.1f}" y="{top+plot_h+20}" text-anchor="middle" class="small">{tick}s</text>')
    row_h = plot_h / len(thresholds)
    for i, (thr, base, coord) in enumerate(thresholds):
        y = top + row_h * i + 16
        body.append(f'<text x="{left-15}" y="{y+12:.1f}" text-anchor="end" class="label">&lt;= {thr}</text>')
        for j, (value, color) in enumerate([(base, "#3267d6"), (coord, "#218c5a")]):
            bar_y = y + j * 18
            x2 = left + value / max_t * plot_w
            body.append(f'<rect x="{left}" y="{bar_y}" width="{x2-left:.1f}" height="13" fill="{color}"/>')
            label = "final eval" if thr == "0.922" and color == "#3267d6" else f"{value}s"
            body.append(f'<text x="{x2+5:.1f}" y="{bar_y+11}" class="small">{label}</text>')
    body.append('<rect x="525" y="52" width="13" height="13" fill="#3267d6"/><text x="545" y="63" class="small">baseline</text>')
    body.append('<rect x="525" y="72" width="13" height="13" fill="#218c5a"/><text x="545" y="83" class="small">coordinate L2 1k</text>')
    body.append(f'<text x="{left+plot_w/2}" y="{h-30}" text-anchor="middle" class="label">wall-clock seconds to threshold</text>')
    write_svg("time_thresholds.svg", w, h, "\n".join(body))


def main() -> None:
    method_pipeline()
    coordinate_tree()
    compression_frontier()
    seed_replication()
    time_thresholds()
    print(f"Wrote SVG figures to {OUT}")


if __name__ == "__main__":
    main()
