import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
CAPITAL_COLOR = "#eb6834"
NONCAPITAL_COLOR = "#2166AC"
INK = "#0b0b0b"
LABEL_OFFSETS = {
    "Chungbuk": (9, 0), "Gyeonggi": (9, 3), "Incheon": (-9, -2),
    "Gyeongnam": (9, 3), "Seoul": (-9, 3), "Gwangju": (9, 4),
    "Jeonnam": (-9, -3), "Sejong": (9, 3), "Daejeon": (0, 12),
    "Gangwon": (-9, 3), "Busan": (-9, -8), "Gyeongbuk": (18, 16),
    "Daegu": (-10, -3), "Chungnam": (10, 2), "Ulsan": (-9, -8), "Jeonbuk": (0, -12),
}


def plot_regions(ax, regions):
    for capital, marker, color in ((False, "o", NONCAPITAL_COLOR), (True, "s", CAPITAL_COLOR)):
        group = regions.loc[regions["capital_area"].eq(capital)]
        ax.scatter(group["network_gain_pct"], group["rmse_traffic_gnar"], s=62, marker=marker,
                   color=color, edgecolor="white", linewidth=1, zorder=3)

    for row in regions.itertuples(index=False):
        dx, dy = LABEL_OFFSETS[row.region]
        align = "left" if dx > 0 else "right" if dx < 0 else "center"
        arrow = None
        if max(abs(dx), abs(dy)) >= 15:
            arrow = dict(arrowstyle="-", linewidth=0.6, color="#52514e", shrinkA=1, shrinkB=4)
        ax.annotate(row.region, (row.network_gain_pct, row.rmse_traffic_gnar),
                    xytext=(dx, dy), textcoords="offset points", ha=align, va="center",
                    fontsize=10.5, color=INK, arrowprops=arrow)

    ax.set(xlim=(28, 96), ylim=(0, 135))
    ax.set_xlabel("Network gain (%)", labelpad=10)
    ax.set_ylabel("Traffic-GNAR RMSE", labelpad=10)
    handles = [
        Line2D([], [], marker="s", ls="", ms=8, color=CAPITAL_COLOR, label="Capital area"),
        Line2D([], [], marker="o", ls="", ms=8.5, color=NONCAPITAL_COLOR, label="Non-capital area"),
    ]
    legend = ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.04),
                       ncol=2, columnspacing=2.2, handletextpad=0.2)
    ax.add_artist(legend)
    rho = regions["network_gain_pct"].rank().corr(regions["rmse_traffic_gnar"].rank())
    rho_label = f"{rho:.2f}".replace("-", "−")
    ax.text(0.96, 0.95, rf"$\rho$ = {rho_label}", transform=ax.transAxes, ha="right", va="top",
            fontsize=11.5, color=INK, bbox=dict(boxstyle="square,pad=0.55", facecolor="white",
                                              edgecolor="#7d7b76", linewidth=0.8))


def plot_region_key(ax, regions):
    ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set(visible=True, color="black", linewidth=0.65)
    ax.text(0.08, 0.965, "Region codes", fontsize=10.5, weight="bold",
            ha="left", va="center", color=INK)
    for index, row in enumerate(regions.itertuples(index=False)):
        y = 0.91 - index * (0.91 - 0.03) / (len(regions) - 1)
        ax.text(0.08, y, f"{row.region} ({row.region_code})", fontsize=10.5,
                ha="left", va="center", color=CAPITAL_COLOR if row.capital_area else NONCAPITAL_COLOR)


def draw_figure(output):
    regions = pd.read_csv(ROOT / "results" / "figure5_regional_forecast_errors.csv")
    regions = regions.sort_values("region_code", key=lambda codes: codes.str[1:].astype(int))
    regions["network_gain_pct"] = 100 * (1 - regions["rmse_traffic_gnar"] / regions["rmse_no_neighbor"])

    available = font_manager.get_font_names()
    font = next(name for name in ("Arial", "Liberation Sans", "DejaVu Sans") if name in available)
    with plt.rc_context({
        "font.family": font, "mathtext.fontset": "custom", "mathtext.rm": font,
        "mathtext.it": f"{font}:italic", "mathtext.bf": f"{font}:bold", "mathtext.cal": f"{font}:italic",
        "font.size": 12, "axes.labelsize": 12, "xtick.labelsize": 11, "ytick.labelsize": 11,
        "legend.fontsize": 11, "legend.frameon": False, "text.color": INK, "axes.linewidth": 1.0,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": "#e6e5e0", "grid.linewidth": 0.7, "figure.facecolor": "white",
        "axes.facecolor": "white",
    }):
        fig, (scatter, key) = plt.subplots(ncols=2, figsize=(8, 5.5), dpi=300,
                                          gridspec_kw={"width_ratios": [3.5, 1]})
        fig.subplots_adjust(left=0.09, right=0.98, bottom=0.13, top=0.88, wspace=0.12)
        plot_regions(scatter, regions)
        plot_region_key(key, regions)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, format="tiff", dpi=600, facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw Figure 5 from the regional six-week forecast errors.")
    parser.add_argument("--output", type=Path, default=ROOT / "figures" / "figure5.tiff", help="Output TIFF path")
    draw_figure(parser.parse_args().output)
