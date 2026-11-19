import numpy as np

from astrotools.nbody import periodic
from astrotools.nbody.cr3bp import CR3BP
from astrotools.trojans import plotting

system = CR3BP(9.54e-4)
JUPITER_PERIOD_YR = 11.86

# Settings for this run
POINT = "L4"
N_ARCS = 6


def to_years(dimensionless_time):
    """Convert CR3BP time (one orbit = 2 pi) to years for Jupiter."""
    return dimensionless_time * JUPITER_PERIOD_YR / (2.0 * np.pi)


def periodicity_error(state, period):
    """How far the orbit ends from where it started after one period, in position units."""
    _, path = periodic.propagate(system, state, period, n_points=2)
    return np.linalg.norm(path[:3, -1] - state[:3])


def dominant_periods(times, x, count=2):
    """Periods (in years) of the strongest peaks in the spectrum of x(t)."""
    spectrum = np.abs(np.fft.rfft(x - x.mean()))
    frequencies = np.fft.rfftfreq(times.size, times[1] - times[0])
    peaks = [k for k in range(1, spectrum.size - 1) if spectrum[k] > spectrum[k - 1] and spectrum[k] >= spectrum[k + 1]]
    peaks = sorted(peaks, key=lambda k: spectrum[k], reverse=True)[:count]
    return [to_years(1.0 / frequencies[k]) for k in peaks]


def main(name=POINT, n_arcs=N_ARCS):
    point = system.lagrange_points()[int(name[1]) - 1]
    equilibrium = np.concatenate([point, np.zeros(3)])
    frequencies, vectors = periodic.linear_modes(system, point)
    periods = 2.0 * np.pi / frequencies
    years = ", ".join(f"{to_years(p):.2f}" for p in periods)
    print(f"{name} linear periods (long, short, vertical): {years} yr")

    long_guess = periodic.initial_guess(point, vectors[:, 0], 0.01, phase_index=1)
    short_guess = periodic.initial_guess(point, vectors[:, 1], 0.01, phase_index=1)
    print(f"Periodicity error of the linear guesses: long {periodicity_error(long_guess, periods[0]):.2e}, short {periodicity_error(short_guess, periods[1]):.2e}")

    single_state, single_period, single_history, _ = periodic.single_shooting(system, long_guess, periods[0])
    print(f"Single shooting: {len(single_history)} iterations, |F| = {single_history[-1]:.1e}, period {to_years(single_period):.2f} yr")
    patch_points, multiple_period, multiple_history, _ = periodic.multiple_shooting(system, long_guess, periods[0], n_arcs)
    print(f"Multiple shooting, {n_arcs} arcs: {len(multiple_history)} iterations, |F| = {multiple_history[-1]:.1e}, period {to_years(multiple_period):.2f} yr")

    quasi_periodic = long_guess + 0.4 * (short_guess - equilibrium)
    times, path = periodic.propagate(system, quasi_periodic, 20 * periods[0], n_points=40000)
    found = dominant_periods(times, path[0])
    print("Dominant periods in x(t) of the quasi-periodic orbit:", ", ".join(f"{p:.1f} yr" for p in found))

    _, long_path = periodic.propagate(system, long_guess, periods[0])
    _, short_path = periodic.propagate(system, short_guess, periods[1])
    _, single_path = periodic.propagate(system, single_state, single_period)
    _, multiple_path = periodic.propagate(system, patch_points[0], multiple_period)

    linear = [("Long period", long_path[0], long_path[1], "-"), ("Short period", short_path[0], short_path[1], "-")]
    plotting.plot_orbits_about_point(linear, point, name, f"Linear modes about {name}", f"figures/linear_modes_{name}.png")

    mixed = [("Quasi-periodic", path[0, :8000], path[1, :8000], "-")]
    plotting.plot_orbits_about_point(mixed, point, name, f"Quasi-periodic orbit about {name}", f"figures/quasi_periodic_{name}.png")

    single = [("Initial guess", long_path[0], long_path[1], "--"), ("Corrected", single_path[0], single_path[1], "-")]
    plotting.plot_orbits_about_point(single, point, name, f"Single shooting about {name}", f"figures/single_shooting_{name}.png")

    multiple = [
        ("Initial guess", long_path[0], long_path[1], "--"),
        ("Corrected", multiple_path[0], multiple_path[1], "-"),
        ("Patch points", patch_points[:, 0], patch_points[:, 1], "o"),
    ]
    plotting.plot_orbits_about_point(multiple, point, name, f"Multiple shooting about {name}", f"figures/multiple_shooting_{name}.png")

    histories = [("Single shooting", single_history), (f"Multiple shooting, {n_arcs} arcs", multiple_history)]
    plotting.plot_convergence(histories, f"Convergence about {name}", f"figures/convergence_{name}.png")


if __name__ == "__main__":
    main()
