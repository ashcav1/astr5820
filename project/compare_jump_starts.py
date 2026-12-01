import json
from pathlib import Path

import numpy as np

from astrotools.trojans import diagnostics as dg

# Settings
RUN_FOLDER = Path("~/trojan_runs").expanduser()
LABELS = ["ctrl", "da2", "I0-5", "I5-10", "I10-15", "I15-20", "I20-30", "I30-40"] # a label nobody has run is skipped
VERSIONS = [("jump", "continued"), ("jump_restart", "restarted")] # (scenario, what to call it)
LI = {"ctrl": (312, 209), "da2": (496, 156)} # li et al 2023a, survivors out of 500 per swarm


def add_up(scenario, label): # every seed of one run, added together per swarm
    totals = {swarm: {"started": 0, "after_jump": 0, "end": 0, "amplitudes": []} for swarm in (4, 5)}
    paths = sorted(RUN_FOLDER.glob(f"{scenario}_{label}_seed*.json"))
    for path in paths:
        with open(path) as handle:
            n_per_swarm = json.load(handle)["n_per_swarm"]
        with np.load(path.with_suffix(".npz")) as result:
            # run_jump's start_swarm is recorded at 15 tau, run_jump_restart keeps that list separately
            jumped = result["after_jump_swarm"] if "after_jump_swarm" in result.files else result["start_swarm"]
            for swarm, total in totals.items():
                total["started"] += n_per_swarm
                total["after_jump"] += int(np.sum(jumped == swarm))
                total["end"] += int(np.sum(result["swarm"] == swarm))
                total["amplitudes"].append(result["amplitude"][result["swarm"] == swarm])
    return len(paths), totals


def print_comparison(label):
    rows = [(name, *add_up(scenario, label)) for scenario, name in VERSIONS]
    rows = [row for row in rows if row[1] > 0] # versions that have been run
    if not rows:
        return
    print(f"\n{label}")
    if label in LI:
        n4, n5 = LI[label]
        print(f"  Li et al.   kept {n4 / 5:.0f}% of L4 and {n5 / 5:.0f}% of L5, N4/N5 = {n4 / n5:.2f}")
    for name, seeds, totals in rows:
        for swarm, total in totals.items():
            small = np.mean(np.concatenate(total["amplitudes"]) < 30.0) # fraction of survivors below 30 deg
            print(f"  {name:<10}  L{swarm}: started {total['started']:5d}, after the jump {total['after_jump']:5d}, "
                  f"at the end {total['end']:5d} ({100 * total['end'] / total['started']:.0f}%), amplitude < 30 deg: {small:.2f}")
        ratio, error = dg.ratio_with_error(totals[4]["end"], totals[5]["end"])
        print(f"  {name:<10}  N4/N5 = {ratio:.2f} +/- {error:.2f} ({seeds} seed{'s' if seeds > 1 else ''})")


if __name__ == "__main__":
    for label in LABELS:
        print_comparison(label)