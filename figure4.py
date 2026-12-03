import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
COLORS = {
    "Traffic-GNAR": "#2166AC",
    "Geographic-GNAR": "#1B9E77",
    "ARIMA": "#CC6677",
    "VAR": "#AA8822",
}
REGIONS = {"Ulsan": "G8", "Jeonbuk": "G12", "Sejong": "G16"}
FORECAST_COLOR = "#E5EEF7"
SIGNIFICANT_COLOR = "#D7301F"


def load_observations():
    incidence = pd.read_excel(
        ROOT / "data" / "regional_influenza_A_incidence_2018_2019.xlsx",
        sheet_name="Weekly incidence",
        usecols=["week_ending", "region_i", "P_i_y", "X_i_t"],
    )
    incidence["weighted_incidence"] = incidence["X_i_t"] * incidence["P_i_y"]
    totals = incidence.groupby("week_ending")[["weighted_incidence", "P_i_y"]].sum()
    observed = incidence.pivot(index="week_ending", columns="region_i", values="X_i_t")
    observed["National"] = totals["weighted_incidence"] / totals["P_i_y"]
    return observed


def panel_title(ax, title):
    ax.text(0, 1.01, title, transform=ax.transAxes, fontsize=13, fontweight="bold",
            ha="left", va="bottom")


def format_incidence_axis(ax, observations, upper_limit, marker_size):
    ax.plot(observations.index, observations, ls="none", marker="o", color="black",
            ms=marker_size, zorder=6)
    ax.set_ylim(-30, upper_limit)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.tick_params(axis="x", pad=1.5)
    ax.grid(axis="y", color="#D8DDE3", alpha=0.5)
    ax.set_axisbelow(True)


def plot_incidence(national_ax, regional_axes, estimates, observed):
    national = estimates.loc[estimates["region"].eq("National")].set_index("date").sort_index()
    fitted = national.loc[national["period"].eq("Estimation")]
    forecast = national.loc[national["period"].eq("Forecasting")]
    forecast_start, forecast_end = forecast.index.min(), forecast.index.max()
    boundary = fitted.index.max() + (forecast_start - fitted.index.max()) / 2
    x_end = forecast_end + pd.Timedelta(days=3)
    national_ax.axvspan(boundary, x_end, color=FORECAST_COLOR, zorder=0)
    national_ax.axvline(boundary, color="#8696A7", ls=":", lw=1.2, zorder=1)
    for zorder, (model, color) in zip([5, 4, 3, 2], COLORS.items()):
        national_ax.plot(fitted.index, fitted[model], color=color, ls="-", zorder=zorder)
        connected = pd.concat([fitted[model].tail(1), forecast[model]])
        national_ax.plot(connected.index, connected, color=color, ls="--", zorder=zorder)

    national_max = max(national[list(COLORS)].max().max(), observed["National"].max())
    format_incidence_axis(national_ax, observed["National"], national_max + (national_max + 30) * 0.25, 2.5)
    panel_title(national_ax, "A.  National incidence")
    first_january = national.index.min().replace(month=1, day=1)
    ticks = pd.date_range(first_january, forecast_end, freq="2MS")
    labels = [date.strftime("%b\n%Y" if date.month == 1 else "%b") for date in ticks]
    national_ax.set_xticks(ticks, labels)
    national_ax.set_xlim(first_january, x_end)
    national_ax.set_ylabel("Incidence")
    for label in national_ax.get_xticklabels():
        label.set_linespacing(1.15)
        label.set_multialignment("center")

    regional = estimates.loc[estimates["region"].isin(REGIONS)]
    regional_observed = observed.loc[forecast.index, list(REGIONS)]
    regional_max = max(regional[list(COLORS)].max().max(), regional_observed.max().max())
    for index, (ax, (region, code)) in enumerate(zip(regional_axes, REGIONS.items())):
        region_forecast = regional.loc[regional["region"].eq(region)].set_index("date").sort_index()
        ax.axvspan(boundary, x_end, color=FORECAST_COLOR, zorder=0)
        for zorder, (model, color) in zip([5, 4, 3, 2], COLORS.items()):
            ax.plot(region_forecast.index, region_forecast[model], color=color, ls="--", zorder=zorder)
        format_incidence_axis(ax, regional_observed[region], regional_max + (regional_max + 30) * 0.08, 3.5)
        panel_title(ax, f"{chr(66 + index)}.  {region} ({code})")
        ax.set_xlim(forecast_start - pd.Timedelta(days=3), x_end)
        ax.set_xticks(forecast.index, forecast.index.isocalendar().week.astype(str))
        ax.set_xlabel("Week")
        ax.set_ylabel("Incidence" if index == 0 else "")
        ax.tick_params(labelleft=index == 0)

    model_order = ["ARIMA", "VAR", "Traffic-GNAR", "Geographic-GNAR"]
    handles = [Line2D([], [], color=COLORS[model], label=model) for model in model_order]
    handles.extend([
        Line2D([], [], color="black", marker="o", ls="none", ms=3.5, label="Observed"),
        Line2D([], [], color="#555555", ls="-", label="Estimation"),
        Line2D([], [], color="#555555", ls="--", label="Forecasting"),
        Patch(facecolor=FORECAST_COLOR, edgecolor="#8696A7", label="Forecast period"),
    ])
    legend = national_ax.legend(
        handles=handles, loc="upper left", ncol=2, fontsize=10, frameon=True,
        facecolor="white", edgecolor="#666666", framealpha=1, fancybox=False,
        handlelength=1.5, handletextpad=0.5, columnspacing=1.0, labelspacing=0.35,
        borderaxespad=0.5, borderpad=0.5,
    )
    legend.set_zorder(10)


def plot_coefficients(axes, coefficients):
    for ax, kind, letter in zip(axes, ["alpha", "beta"], "EF"):
        panel = coefficients.loc[coefficients["param_type"].eq(kind)].sort_values(["lag", "stage"])
        labels = []
        for position, row in enumerate(panel.itertuples()):
            color = SIGNIFICANT_COLOR if row.p_value < 0.05 else "#222222"
            ax.errorbar(position, row.estimate, yerr=1.96 * row.std_error, fmt="o",
                        color=color, ecolor=color, capsize=5, capthick=1.4, ms=5,
                        elinewidth=2.5, zorder=3)
            if kind == "alpha":
                labels.append(rf"$\alpha_{{{row.lag}}}$")
            else:
                labels.append(rf"$\beta_{{{row.lag},{int(row.stage)}}}$")
        ax.set_xticks(range(len(panel)), labels)
        ax.set_xlim(-0.5, len(panel) - 0.5)
        ax.margins(y=0.22)
        ax.axhline(0, color="#888888", ls="--", lw=1)
        panel_title(ax, f"{letter}.")
        ax.set_xlabel("Autoregressive coefficient" if kind == "alpha" else "Network coefficient")
        ax.grid(axis="y", color="#D8DDE3", alpha=0.5)
        ax.set_axisbelow(True)
        handle = Line2D([], [], ls="none", marker="o", color=SIGNIFICANT_COLOR, ms=5, label="p < 0.05")
        ax.legend(handles=[handle], loc="upper right", fontsize=10, frameon=True, facecolor="white",
                  edgecolor="#666666", framealpha=1, fancybox=False, handletextpad=0.4,
                  borderaxespad=0.5, borderpad=0.4, labelspacing=0.3)
    axes[0].set_ylabel("Estimated coefficient")


def draw_figure(output):
    estimates = pd.read_csv(RESULTS / "figure4_incidence_estimates.csv", parse_dates=["date"])
    coefficients = pd.read_csv(RESULTS / "figure4_coefficients.csv")
    observed = load_observations()
    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    font = next(name for name in ("Arial", "Liberation Sans", "DejaVu Sans") if name in available_fonts)
    plt.rcParams.update({
        "font.family": font, "font.size": 12, "axes.labelsize": 11, "axes.titlesize": 13,
        "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1,
        "axes.unicode_minus": False, "mathtext.fontset": "custom", "mathtext.rm": font,
        "mathtext.it": f"{font}:italic", "mathtext.bf": f"{font}:bold", "lines.linewidth": 1.8,
    })
    fig = plt.figure(figsize=(7.2, 8.2), layout="constrained", dpi=300)
    fig.get_layout_engine().set(h_pad=0.08)
    rows = fig.add_gridspec(3, 1, height_ratios=[1, 1, 1.1], hspace=0.12)
    national_ax = fig.add_subplot(rows[0, 0])
    regional_grid = rows[1, 0].subgridspec(1, 3, wspace=0.02)
    regional_axes = [fig.add_subplot(cell) for cell in regional_grid]
    coefficient_grid = rows[2, 0].subgridspec(1, 2, wspace=0.04)
    coefficient_axes = [fig.add_subplot(cell) for cell in coefficient_grid]
    plot_incidence(national_ax, regional_axes, estimates, observed)
    plot_coefficients(coefficient_axes, coefficients)
    fig.draw_without_rendering()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, format="tiff", dpi=600, bbox_inches="tight", facecolor="white",
                pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw Figure 4 from the published incidence and model results.")
    parser.add_argument("--output", type=Path, default=ROOT / "figures" / "figure4.tiff", help="Output TIFF path")
    draw_figure(parser.parse_args().output)
