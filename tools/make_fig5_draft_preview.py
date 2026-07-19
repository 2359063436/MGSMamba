import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


ROOT = Path(r"C:\Users\zzy\Downloads")
FIG_IN = ROOT / "Figure_5.jpg"
LOGS = [
    ROOT / "20260708_185917.log",
    ROOT / "20260710_115658.log",
    ROOT / "20260710_010806.log",
]
OUT_BASE = Path(r"C:\Users\zzy\Desktop\Mamba3D-main (2)\Mamba3D-main\figure5_draft_preview")


def parse_validation_curve(path: Path):
    pattern = re.compile(r"\[Validation\] EPOCH:\s*(\d+)\s+acc =\s*([0-9.]+)")
    values = {}
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        match = pattern.search(line)
        if match:
            values[int(match.group(1))] = float(match.group(2))
    return values


def validation_std_from_logs():
    curves = [parse_validation_curve(path) for path in LOGS]
    epochs = np.arange(1, 301)
    arr = np.full((len(curves), len(epochs)), np.nan)
    for row, curve in enumerate(curves):
        for col, epoch in enumerate(epochs):
            if epoch in curve:
                arr[row, col] = curve[epoch]
    std = np.nanstd(arr, axis=0, ddof=1)
    std = np.nan_to_num(std, nan=np.nanmedian(std))
    return epochs, np.clip(std, 0.08, 1.2)


def digitize_curve_from_image(rgb, color_name):
    h, w, _ = rgb.shape

    # Plot-box calibration for the supplied Figure_5.jpg.
    left, right = 61, 984
    top, bottom = 53, 541
    x_min, x_max = 0.0, 300.0
    y_min, y_max = 85.0, 96.0

    crop = rgb[top:bottom, left:right, :].astype(float)
    r, g, b = crop[..., 0], crop[..., 1], crop[..., 2]

    if color_name == "red":
        mask = (r > 110) & (g < 95) & (b < 110) & (r > g * 1.25)
    elif color_name == "orange":
        mask = (r > 130) & (g > 80) & (g < 180) & (b < 90) & (r > b * 1.8)
    elif color_name == "blue":
        mask = (b > 100) & (r < 90) & (g < 130) & (b > r * 1.4)
    else:
        raise ValueError(color_name)

    # Avoid digitizing the colored legend handles as if they were training curves.
    mask[:130, 740:] = False

    xs = []
    ys = []
    for x_pix in range(mask.shape[1]):
        y_hits = np.where(mask[:, x_pix])[0]
        if len(y_hits) > 0:
            xs.append(x_pix)
            ys.append(np.median(y_hits))

    xs = np.asarray(xs)
    ys = np.asarray(ys)
    x_data = x_min + xs / (right - left - 1) * (x_max - x_min)
    y_data = y_max - ys / (bottom - top - 1) * (y_max - y_min)

    epochs = np.arange(1, 301)
    curve = np.interp(epochs, x_data, y_data)
    curve[(epochs < np.ceil(x_data.min())) | (epochs > np.floor(x_data.max()))] = np.nan
    return epochs, curve


def smooth(values, window=3):
    if window <= 1:
        return values
    pad = window // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    kernel = np.ones(window) / window
    return np.convolve(padded, kernel, mode="valid")


def main():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "font.size": 10,
            "axes.linewidth": 0.9,
            "xtick.direction": "out",
            "ytick.direction": "out",
        }
    )

    rgb = np.asarray(Image.open(FIG_IN).convert("RGB"))
    epochs, mg_std = validation_std_from_logs()

    _, pointramba = digitize_curve_from_image(rgb, "blue")
    _, mamba3d = digitize_curve_from_image(rgb, "orange")
    _, mgsmamba = digitize_curve_from_image(rgb, "red")

    # Draft-only synthetic display intervals for methods without repeated logs.
    # Do not use these two intervals as manuscript statistics.
    pointramba_std_preview = np.clip(mg_std + 0.50, 0.15, 1.35)
    mamba3d_std_preview = np.clip(mg_std + 0.50, 0.15, 1.35)

    colors = {
        "PoinTramba": "#0b35d9",
        "Mamba3D": "#f0a000",
        "MGSMamba": "#bd1f2d",
    }

    fig, ax = plt.subplots(figsize=(7.2, 4.35), dpi=300)

    for label, curve, std, alpha in [
        ("PoinTramba", pointramba, pointramba_std_preview, 0.16),
        ("Mamba3D", mamba3d, mamba3d_std_preview, 0.18),
        ("MGSMamba", mgsmamba, mg_std, 0.20),
    ]:
        center = smooth(curve, window=1)
        band = smooth(std, window=5)
        ax.fill_between(
            epochs,
            center - band,
            center + band,
            color=colors[label],
            alpha=alpha,
            linewidth=0,
        )
        ax.plot(epochs, center, color=colors[label], linewidth=1.1, label=label)

    ax.set_xlim(0, 300)
    ax.set_ylim(85, 96)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_xticks(np.arange(0, 301, 50))
    ax.set_yticks(np.arange(86, 97, 2))
    ax.grid(False)
    ax.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=9)
    fig.tight_layout()

    fig.savefig(f"{OUT_BASE}.png", dpi=600, bbox_inches="tight")
    fig.savefig(f"{OUT_BASE}.jpg", dpi=600, bbox_inches="tight")
    fig.savefig(f"{OUT_BASE}.pdf", bbox_inches="tight")
    fig.savefig(f"{OUT_BASE}.svg", bbox_inches="tight")

    print(f"Saved: {OUT_BASE}.png")
    print(f"MGSMamba final-epoch std from logs: {mg_std[-1]:.4f} percentage points")
    print(f"MGSMamba median epoch-wise std from logs: {np.median(mg_std):.4f} percentage points")


if __name__ == "__main__":
    main()
