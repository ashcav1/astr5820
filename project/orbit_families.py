"""Families of periodic orbits about L4 or L5 by pseudo-arclength continuation."""

import sys

import numpy as np

from astrotools.nbody import periodic
from astrotools.nbody.cr3bp import CR3BP
from astrotools.trojans import plotting

system = CR3BP(9.54e-4)
JUPITER_PERIOD_YR = 11.86

# (name for titles, name for files, mode from slowest, phase index, step, number of orbits)
FAMILIES = [
    ("Long period", "long_period", 0, 1, 0.01, 40),
    ("Short period", "short_period", 1, 1, 0.005, 40),
    ("Vertical", "vertical", 2, 2, 0.005, 40),
]


def to_years(dimensionless_time):
    """Convert CR3BP time (one orbit = 2 pi) to years for Jupiter."""
    return dimensionless_time * JUPITER_PERIOD_YR / (2.0 * np.pi)


def compute_family(point, frequency, vector, phase_index, step, n_members, n_arcs):
    """Start from a small orbit on one linear mode and continue the family away from the point."""
    guess = periodic.initial_guess(point, vector, 0.005, phase_index)
    return periodic.pseudo_arclength(system, point, guess, 2.0 * np.pi / frequency, step, n_members, phase_index, n_arcs)


def main(name, n_arcs):
    point = system.lagrange_points()[int(name[1]) - 1]
    frequencies, vectors = periodic.linear_modes(system, point)
    summary = []
    for title, slug, mode, phase_index, step, n_members in FAMILIES:
        family = compute_family(point, frequencies[mode], vectors[:, mode], phase_index, step, n_members, n_arcs)
        jacobi = [system.jacobi(state) for state, _ in family]
        years = [to_years(period) for _, period in family]
        print(f"{title}: {len(family)} orbits, C from {jacobi[0]:.6f} to {jacobi[-1]:.6f}, period {years[0]:.2f} to {years[-1]:.2f} yr")

        shown = family[:: max(1, len(family) // 15)]
        paths = []
        for state, period in shown:
            _, path = periodic.propagate(system, state, period, n_points=1500)
            paths.append((path[0], path[1], path[2]))
        shown_jacobi = [system.jacobi(state) for state, _ in shown]
        plotting.plot_family(paths, shown_jacobi, point, name, f"{title} family about {name}", f"figures/family_{slug}_{name}.png")
        summary.append((title, jacobi, years))

    plotting.plot_family_periods(summary, f"Families about {name}", f"figures/family_periods_{name}.png")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1)
