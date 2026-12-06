"""Draw the README charts as plain SVG (no plotting library needed).

Reads results/metrics.json (softmax) and results/metrics_bpr.json (BPR) and writes
  results/test_metrics.svg   test Recall@10, HR@10, NDCG@10 per model
  results/val_curve.svg      validation Recall@10 per epoch, both losses

Usage:  python src/plot_results.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"

FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif"
INK, MUTED, GRID = "#111111", "#6b6b6b", "#e6e6e6"
COLORS = {"softmax": "#e8553f", "bpr": "#2f6bd0", "popularity": "#b5b5b5"}
LABELS = {"softmax": "In-batch softmax + logQ", "bpr": "BPR, 4 random negatives", "popularity": "Most popular pins"}


def svg(w, h, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'font-family="{FONT}">\n<rect width="{w}" height="{h}" fill="#ffffff"/>\n{body}\n</svg>\n')


def text(x, y, s, size=13, fill=INK, weight=400, anchor="start"):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>'


def hbar(x, y, w, h, color, r=4):
    """Horizontal bar: square at the baseline (left), 4px rounded data end (right)."""
    r = min(r, w / 2, h / 2)
    return (f'<path d="M{x:.1f},{y:.1f} H{x + w - r:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} '
            f'V{y + h - r:.1f} Q{x + w:.1f},{y + h:.1f} {x + w - r:.1f},{y + h:.1f} H{x:.1f} Z" fill="{color}"/>')


def legend(x, y, keys):
    out = []
    for k in keys:
        out.append(f'<rect x="{x}" y="{y - 9}" width="10" height="10" rx="2" fill="{COLORS[k]}"/>')
        out.append(text(x + 16, y, LABELS[k], 12, MUTED))
        x += 32 + 6.6 * len(LABELS[k])
    return "\n".join(out)


def test_metrics_chart(runs):
    keys = ["popularity", "softmax", "bpr"]
    panels = [("Recall@10", "all 9,916 pins", lambda v: f"{v * 100:.1f}%"),
              ("HR@10", "1 vs 99 negatives", lambda v: f"{v * 100:.1f}%"),
              ("NDCG@10", "1 vs 99 negatives", lambda v: f"{v:.3f}")]
    W, pw, gap, bar, step = 900, 272, 42, 20, 30
    x0, top = 24, 92
    body = [text(x0, 34, "Test metrics, Pinterest-20", 18, weight=700),
            text(x0, 56, "Each user's held out pin, scored once with the epoch picked on validation", 13, MUTED),
            legend(x0, 80, keys)]
    for p, (name, sub, fmt) in enumerate(panels):
        px = x0 + p * (pw + gap)
        body += [text(px, top + 24, name, 14, weight=700), text(px, top + 42, sub, 12, MUTED)]
        vmax = max(runs[k][name] for k in keys)
        base_y = top + 56
        body.append(f'<line x1="{px}" y1="{base_y - 4}" x2="{px}" y2="{base_y + step * len(keys) - 6}" stroke="{GRID}"/>')
        for i, k in enumerate(keys):
            v = runs[k][name]
            w = max(2.0, (pw - 64) * v / vmax)
            y = base_y + i * step
            body.append(hbar(px, y, w, bar, COLORS[k]))
            body.append(text(px + w + 6, y + 15, fmt(v), 13, INK, 600))
    return svg(W, base_y + step * len(keys) + 14, "\n".join(body))


def val_curve_chart(hist):
    W, H = 900, 360
    left, right, top, bottom = 64, 190, 96, 48
    pw, ph = W - left - right, H - top - bottom
    max_ep = max(r["epoch"] for h in hist.values() for r in h["history"])
    ymax = max(r["val_Recall@10"] for h in hist.values() for r in h["history"])
    ytop = (int(ymax * 100 / 2) + 1) * 2 / 100  # round up to the next 2 percentage points
    X = lambda e: left + (e - 1) / max(1, max_ep - 1) * pw
    Y = lambda v: top + ph - v / ytop * ph
    body = [text(24, 34, "Validation Recall@10 per epoch", 18, weight=700),
            text(24, 56, "Training stops after two epochs without improvement; the ringed dot is the epoch kept", 13, MUTED),
            legend(24, 80, list(hist))]
    for t in range(0, int(round(ytop * 100)) + 1, 2):
        y = Y(t / 100)
        body.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + pw}" y2="{y:.1f}" stroke="{GRID}"/>')
        body.append(text(left - 10, y + 4, f"{t}%", 12, MUTED, anchor="end"))
    for e in range(1, max_ep + 1):
        body.append(text(X(e), top + ph + 22, str(e), 12, MUTED, anchor="middle"))
    body.append(text(left + pw / 2, H - 6, "epoch", 12, MUTED, anchor="middle"))
    for k, h in hist.items():
        pts = [(X(r["epoch"]), Y(r["val_Recall@10"])) for r in h["history"]]
        path = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(pts))
        body.append(f'<path d="{path}" fill="none" stroke="{COLORS[k]}" stroke-width="2" '
                    f'stroke-linejoin="round" stroke-linecap="round"/>')
        for r, (x, y) in zip(h["history"], pts):
            best = r["epoch"] == h["best_epoch"]
            body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{6 if best else 4}" fill="{COLORS[k]}" '
                        f'stroke="#ffffff" stroke-width="2"/>')
            if best:
                body.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="10" fill="none" stroke="{COLORS[k]}" stroke-width="1.5"/>')
        b = next(r for r in h["history"] if r["epoch"] == h["best_epoch"])
        lx, ly = pts[-1]
        body.append(text(lx + 14, ly + 4, f"{LABELS[k].split(',')[0].split(' +')[0]}", 12, INK, 600))
        body.append(text(lx + 14, ly + 19, f"best {b['val_Recall@10'] * 100:.2f}% @ epoch {b['epoch']}", 12, MUTED))
    return svg(W, H, "\n".join(body))


def main():
    softmax = json.loads((RES / "metrics.json").read_text())
    bpr = json.loads((RES / "metrics_bpr.json").read_text())
    runs = {"popularity": softmax["popularity_baseline"], "softmax": softmax["two_tower"], "bpr": bpr["two_tower"]}
    (RES / "test_metrics.svg").write_text(test_metrics_chart(runs), encoding="utf-8")
    (RES / "val_curve.svg").write_text(val_curve_chart({"softmax": softmax, "bpr": bpr}), encoding="utf-8")
    print("wrote results/test_metrics.svg and results/val_curve.svg")


if __name__ == "__main__":
    main()
