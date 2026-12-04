# FILE: project/report_figures.py
# the final report's figures, white for print, and every number the report quotes; run from the repo root
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

sys.path.insert(0, "project")
import analyze_runs # noqa: E402
from astrotools.trojans import compare, plotting # noqa: E402
from astrotools.trojans import diagnostics as dg # noqa: E402
from astrotools.trojans import scenarios as sc # noqa: E402

OUTFOLDER = Path("figures/report")
FONT = 9 # pt at printed size
WIDTH = 7.0 # in, the report's text width
INK = "#1a1a1a" # observed data and all text
SIZE_BINS = [(0, 10), (10, 20), (20, 60)] # deg, wide bins for the two size groups
E_BINS = [(0.0, 0.03), (0.03, 0.06), (0.06, 0.09), (0.09, 0.12), (0.12, 0.2), (0.2, 0.3)] # proper e for the observed, 2,000-yr mean e for the runs
D_BINS = [(0.0, 0.03), (0.03, 0.06), (0.06, 0.09), (0.09, 0.12), (0.12, 0.16), (0.16, 0.25)] # au, proper a - a_J
A_J = 5.2075 # au, jupiter's mean a in the catalog
MU = sc.M_JUPITER / (1.0 + sc.M_JUPITER)
MIN_IN_BIN = 20 # trojans in both swarms together, fewer and a bin is left out
CHI_BANDS = 4 # the bands below 20 deg


def white_style(): # same palette and fonts as the talk, on white paper
    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "savefig.edgecolor": "white",
                         "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#555555", "grid.color": "#e4e4e4",
                         "xtick.color": INK, "ytick.color": INK, "legend.labelcolor": INK, "font.size": FONT, "lines.linewidth": 1.5, "lines.markersize": 4.5})


def draw(ax, x, y, color, linestyle="-", marker="o", label=None): # lines and markers only, no error bars (asked Dec 3)
    ax.plot(x, y, color=color, linestyle=linestyle, marker=marker, label=label)


def models(runs): # (label, centres, ratios, errors, color, line style, marker) for each inclination scan
    curve = lambda scenario, prefix: analyze_runs.inclination_curve(runs, scenario, prefix)
    growth = runs[(runs["scenario"] == "growth") & (runs["label"] == "inward")]
    ratio, error = dg.ratio_with_error(growth["N4"].sum(), growth["N5"].sum())
    return [("Planet flyby, 1 Jupiter mass", *curve("passing", "I"), plotting.PURPLE, "--", "s"),
            ("Planet flyby, 1.5 Jupiter masses", *curve("passing", "m15I"), plotting.PURPLE, "-", "^"),
            ("Jumping Jupiter, after warm start", *curve("jump", "I"), plotting.ORANGE, "--", "s"),
            ("Jumping Jupiter, from seeded state", *curve("jump_restart", "I"), plotting.ORANGE, "-", "^"),
            ("Growth, inward migration", np.array([2.5]), np.array([ratio]), np.array([error]), plotting.BLUE, "-", "D")]


def chi_square(rows, ratios, errors): # sum over the bands below 20 deg of (model - observed)^2 / (model error^2 + observed error^2)
    total = 0.0
    for k in range(CHI_BANDS):
        observed, observed_error = rows[k][4], rows[k][5]
        total += (ratios[k] - observed) ** 2 / (errors[k] ** 2 + observed_error ** 2)
    return total


def element_curve(runs, scenario, prefix, key, bins, weights): # survivors' N4/N5 per bin of e or proper a - a_J, inclination bands weighted like the observed ones
    scan = runs[(runs["scenario"] == scenario) & runs["label"].str.startswith(prefix)]
    kept, raw = np.zeros((2, len(bins))), np.zeros(len(bins))
    for label, group in scan.groupby("label"):
        weight = weights.get(group["inc_min"].iloc[0], 1.0) / group["n_per_swarm"].sum() # growth runs are one flat band, weight 1
        for path in group["results_file"]:
            with np.load(path) as result:
                swarm = result["swarm"]
                values = result["e"] if key == "e" else A_J * np.sqrt(3.0 * MU) * np.radians(result["amplitude"]) # linear libration theory, d = a_J sqrt(3 mu) D
            for k, (low, high) in enumerate(bins):
                inside = (values >= low) & (values < high)
                raw[k] += np.count_nonzero(inside)
                for row, s in enumerate((4, 5)):
                    kept[row, k] += weight * np.count_nonzero(inside & (swarm == s))
    shown = (raw >= MIN_IN_BIN) & (kept[0] > 0) & (kept[1] > 0)
    return np.array([(low + high) / 2.0 for low, high in bins])[shown], kept[0, shown] / kept[1, shown]


def observed_figure(table, background): # N4/N5 against proper inclination, all background trojans and two size groups
    rows = compare.ratio_by_bin(background["I_p"], background["swarm"], compare.INCLINATION_BINS)
    fig, ax = plt.subplots(figsize=(0.52 * WIDTH, 1.7))
    draw(ax, [(a + b) / 2.0 for a, b, *_ in rows], [r[4] for r in rows], INK, label="All Trojans")
    print("observed by inclination:", [(a, b, n4, n5, round(r, 2), round(e, 2)) for a, b, n4, n5, r, e in rows])
    for label, low, high, color, marker in (("Large Trojans", 0.0, 12.0, plotting.PURPLE, "s"), ("Small Trojans", 12.0, 13.8, plotting.ORANGE, "^")):
        group = table[(table["family"] == "") & (table["H"] >= low) & (table["H"] < high)]
        broad = compare.ratio_by_bin(group["I_p"], group["swarm"], SIZE_BINS)
        draw(ax, [(a + b) / 2.0 for a, b, *_ in broad], [r[4] for r in broad], color, marker=marker, label=label)
        print(label, [(round(r, 2), round(e, 2)) for *_, r, e in broad])
    ax.set_xlabel("Proper inclination (deg)")
    ax.set_ylabel("$N_4/N_5$")
    plotting.outside_legend(ax)
    plotting.save(fig, OUTFOLDER / "observed.pdf")
    return rows


def comparison_figure(rows, curves, background, runs): # every experiment against the observed ratio, by inclination, eccentricity and proper a - a_J
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.0))
    ax = axes[0]
    draw(ax, [(a + b) / 2.0 for a, b, *_ in rows], [r[4] for r in rows], INK)
    for label, x, y, _, color, linestyle, marker in curves:
        draw(ax, x, y, color, linestyle, marker)
    ax.set_xlabel("Inclination (deg)")
    weights = {low: n4 + n5 for low, high, n4, n5, *_ in rows}
    observed_values = {"e": background["e_p"], "d": background["a_p"] - A_J}
    scans = [("passing", "I"), ("passing", "m15I"), ("jump", "I"), ("jump_restart", "I"), ("growth", "inward")] # same order as curves
    for ax, key, bins, xlabel, ylim in ((axes[1], "e", E_BINS, "Eccentricity", (0.35, 3.5)), (axes[2], "d", D_BINS, "Proper $a-a_J$ (AU)", (0.15, 10.0))):
        element_rows = [r for r in compare.ratio_by_bin(observed_values[key], background["swarm"], bins) if r[2] + r[3] >= MIN_IN_BIN and r[3] > 0]
        draw(ax, [(a + b) / 2.0 for a, b, *_ in element_rows], [r[4] for r in element_rows], INK)
        print(f"observed by {key}:", [(a, b, round(r, 2), round(e, 2)) for a, b, n4, n5, r, e in element_rows])
        for (scenario, prefix), (_, _, _, _, color, linestyle, marker) in zip(scans, curves):
            x, y = element_curve(runs, scenario, prefix, key, bins, weights)
            draw(ax, x, y, color, linestyle, marker)
            print(f"  {scenario} {prefix} by {key}:", [(round(a, 3), round(b, 2)) for a, b in zip(x, y)])
        ax.set_xlabel(xlabel)
        ax.set_xlim(0.0, bins[-1][1])
        ax.set_yscale("log") # on a log axis 2 and 1/2 sit equally far from 1
        ax.yaxis.set_major_locator(FixedLocator([0.25, 0.5, 1.0, 2.0, 4.0, 8.0]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_ylim(*ylim)
    axes[0].set_ylabel("$N_4/N_5$")
    handles = [Line2D([], [], color=INK, marker="o", label="Observed")] + [Line2D([], [], color=c, linestyle=ls, marker=m, label=l) for l, _, _, _, c, ls, m in curves]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02)) # below the panels, outside the axes
    fig.tight_layout(rect=(0, 0.17, 1, 1))
    plotting.save(fig, OUTFOLDER / "comparison.pdf")


def main():
    plotting.SHOW_FIGURES = False
    white_style()
    table = pd.read_csv("data/trojans/observed.csv", dtype={"id": str}, keep_default_na=False, na_values=[""])
    table["family"] = table["family"].fillna("")
    background = analyze_runs.observed_background()
    runs = analyze_runs.load_runs()
    rows = observed_figure(table, background)
    curves = models(runs)
    comparison_figure(rows, curves, background, runs)
    print("chi-square over the bands below 20 deg:")
    for label, x, y, error, *_ in curves[:4]:
        print(f"  {label:36s} {chi_square(rows, y, error):6.1f}  curve {np.round(y, 2)}")
    print(f"  {'equal swarms':36s} {chi_square(rows, np.ones(CHI_BANDS), np.zeros(CHI_BANDS)):6.1f}")
    print("weighted overall ratios:")
    for scenario, prefix in (("passing", "I"), ("passing", "m15I"), ("passing", "m3I"), ("jump", "I"), ("jump_restart", "I")):
        print(f"  {scenario} {prefix}: {analyze_runs.weighted_ratio(runs, scenario, prefix, background):.2f}")


if __name__ == "__main__":
    main()
