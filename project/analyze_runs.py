# FILE: project/analyze_runs.py
import json
from pathlib import Path

import numpy as np
import pandas as pd

from astrotools.trojans import compare, plotting
from astrotools.trojans import diagnostics as dg

RUN_FOLDER = Path("~/trojan_runs").expanduser()
H_LIMIT = 13.8


def load_runs(): # one row per run: its settings, N4, N5 and where its .npz is
    rows = []
    for path in sorted(RUN_FOLDER.glob("*.json")):
        with open(path) as handle:
            info = json.load(handle)
        info["results_file"] = str(path.with_suffix(".npz"))
        rows.append(info)
    return pd.DataFrame(rows) # list of dicts -> table


def print_summary(runs): # counts added over seeds before dividing
    print(f"{'scenario':<13} {'label':<10} {'seeds':>5} {'N4':>6} {'N5':>6} {'N4/N5':>12}")
    grouped = runs.groupby(["scenario", "label"], sort=False)
    for (scenario, label), group in grouped: # group = just the runs with this scenario and label
        n4, n5 = group["N4"].sum(), group["N5"].sum()
        ratio, error = dg.ratio_with_error(n4, n5)
        print(f"{scenario:<13} {label:<10} {len(group):>5} {n4:>6} {n5:>6} {ratio:>6.2f} +/- {error:.2f}")


def observed_background(): # day 11's table, H < 13.8 and no families
    # keep_default_na=False so an empty family name stays "" instead of NaN
    table = pd.read_csv("data/trojans/observed.csv", dtype={"id": str}, keep_default_na=False, na_values=[""])
    table["family"] = table["family"].fillna("")
    return table[(table["H"] < H_LIMIT) & (table["family"] == "")]


def inclination_curve(runs, scenario, prefix="I"): # bin centres, ratios, errors for one inclination scan
    scan = runs[(runs["scenario"] == scenario) & runs["label"].str.startswith(prefix)] # "I" doesn't match "m15I..."
    centres, ratios, errors = [], [], []
    for label, group in scan.groupby("label"):
        centres.append(0.5 * (group["inc_min"].iloc[0] + group["inc_max"].iloc[0]))
        ratio, error = dg.ratio_with_error(group["N4"].sum(), group["N5"].sum())
        ratios.append(ratio)
        errors.append(error)
    order = np.argsort(centres) # labels sort as text (I10 before I5), so sort by centre
    return np.array(centres)[order], np.array(ratios)[order], np.array(errors)[order]


def weighted_ratio(runs, scenario, prefix, background): # overall N4/N5 if the trojans started with today's inclinations
    rows = compare.ratio_by_bin(background["I_p"], background["swarm"], compare.INCLINATION_BINS)
    weights = {low: n4 + n5 for low, high, n4, n5, *_ in rows} # observed objects per band, keyed by lower edge
    scan = runs[(runs["scenario"] == scenario) & runs["label"].str.startswith(prefix)]
    kept4, kept5 = 0.0, 0.0
    for label, group in scan.groupby("label"):
        weight = weights[group["inc_min"].iloc[0]] # the 30-40 run takes the 30-60 observed weight
        started = group["n_per_swarm"].sum()
        kept4 += weight * group["N4"].sum() / started # surviving fraction times weight
        kept5 += weight * group["N5"].sum() / started
    return kept4 / kept5


def model_curves(runs): # one curve per inclination scan for the decision figure
    scans = [
        ("passing", "I", plotting.PASSING_COLOR, "Planet through L5, 1 Jupiter mass"),
        ("passing", "m15I", plotting.PASSING_HEAVY_COLOR, "Planet through L5, 1.5 Jupiter masses"),
        ("jump", "I", plotting.JUMP_COLOR, "Jupiter jump, continued after the prerun"),
        ("jump_restart", "I", plotting.JUMP_RESTART_COLOR, "Jupiter jump, restarted like Li et al."),
    ]
    curves = []
    for scenario, prefix, color, label in scans:
        centres, ratios, errors = inclination_curve(runs, scenario, prefix)
        curves.append((label, centres, ratios, errors, color))
    return curves


def amplitude_table(runs, background): # median libration amplitude in each swarm, observed vs every run
    print(f"\n{'sample':<22} {'median L4':>10} {'median L5':>10}")
    l4, l5 = background[background["swarm"] == 4], background[background["swarm"] == 5]
    print(f"{'observed':<22} {l4['D'].median():>10.1f} {l5['D'].median():>10.1f}")
    for (scenario, label), group in runs.groupby(["scenario", "label"], sort=False):
        if label.startswith(("I", "m15I", "m3I")): # skip the inclination scans
            continue
        amplitudes, swarms = [], []
        for path in group["results_file"]:
            with np.load(path) as result: # closes the file when done
                amplitudes.append(result["amplitude"])
                swarms.append(result["swarm"])
        amplitudes, swarms = np.concatenate(amplitudes), np.concatenate(swarms) # all seeds together
        if np.any(swarms == 4) and np.any(swarms == 5):
            name = f"{scenario} {label}"
            print(f"{name:<22} {np.median(amplitudes[swarms == 4]):>10.1f} {np.median(amplitudes[swarms == 5]):>10.1f}")


if __name__ == "__main__":
    all_runs = load_runs()
    print_summary(all_runs)
    target = observed_background()
    amplitude_table(all_runs, target)
    print(f"\nWeighted overall N4/N5: observed {(target['swarm'] == 4).sum() / (target['swarm'] == 5).sum():.2f}")
    for scenario, prefix, name in [("passing", "I", "1 Jupiter mass"), ("passing", "m15I", "1.5 Jupiter masses"),
                                   ("passing", "m3I", "3 Jupiter masses"), ("jump", "I", "jump"),
                                   ("jump_restart", "I", "jump, restarted")]:
        print(f"  {name:<20} {weighted_ratio(all_runs, scenario, prefix, target):.2f}")
    observed_rows = compare.ratio_by_bin(target["I_p"], target["swarm"], compare.INCLINATION_BINS)
    plotting.plot_model_comparison(observed_rows, model_curves(all_runs), "figures/ratio_vs_inclination_models.png")
    plotting.show()