import numpy as np

from astrotools.nbody import periodic
from astrotools.nbody.cr3bp import CR3BP
from astrotools.trojans import plotting

system = CR3BP(9.54e-4)
JUPITER_PERIOD_YR = 11.86
START_SIZE = 5e-4

POINT = "L4"
N_ARCS = 4

# name for titles, name for files, "planar" or "vertical", mode (only for L4 L5 since they have the long and short modes) in that plane from slowest, step, number of orbits
FAMILIES = [
    ("Family", "test_family", "vertical", 0, 0.01, 400)
]


def to_years(dimensionless_time):
    return dimensionless_time * JUPITER_PERIOD_YR / (2.0 * np.pi)


def compute_family(point, plane, mode, step, n_members, n_arcs):
    frequencies, vectors = periodic.modes_in_plane(system, point, plane)
    phase_index = periodic.PHASE_INDEX[plane]
    guess = periodic.initial_guess(point, vectors[:, mode], START_SIZE, phase_index)
    return periodic.pseudo_arclength(system, point, guess, 2.0 * np.pi / frequencies[mode], step, n_members, phase_index, n_arcs)


def main(name=POINT, n_arcs=N_ARCS):
    point = system.lagrange_points()[int(name[1]) - 1]
    summary = []
    for title, slug, plane, mode, step, n_members in FAMILIES:
        family = compute_family(point, plane, mode, step, n_members, n_arcs)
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

    plotting.show()


if __name__ == "__main__":
    main()
