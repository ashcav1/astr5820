import numpy as np

from astrotools.nbody.cr3bp import CR3BP
from astrotools.trojans import plotting

MU_JUPITER = 9.54e-4
JUPITER_PERIOD_YR = 11.86


def describe_point(name, eigenvalues): # is an eq point stable, timescale
    growth = eigenvalues.real.max()
    frequencies = np.unique(np.round(np.abs(eigenvalues.imag), 5))
    frequencies = frequencies[frequencies > 0.0]
    if growth > 1e-9:
        efold_years = JUPITER_PERIOD_YR / (2.0 * np.pi * growth)
        print(f"{name}: UNSTABLE  growth rate {growth:.4f}  e-folds in {efold_years:.2f} yr")
    else:
        periods = JUPITER_PERIOD_YR / frequencies
        text = ", ".join(f"{p:.1f} yr" for p in periods)
        print(f"{name}: stable    periods {text}")


def print_jupiter_table(): #prints eq pts and stability
    system = CR3BP(MU_JUPITER)
    for index, name in enumerate(plotting.LAGRANGE_NAMES):
        describe_point(name, system.eigenvalues_at(index))


def routh_curves(mus):
    slow, fast, growth = np.empty(mus.size), np.empty(mus.size), np.empty(mus.size)
    for k, mu in enumerate(mus):
        a = 27.0 * mu * (1.0 - mu) / 4.0
        disc = 1.0 - 4.0 * a
        if disc >= 0.0:
            slow[k] = np.sqrt((1.0 - np.sqrt(disc)) / 2.0)
            fast[k] = np.sqrt((1.0 + np.sqrt(disc)) / 2.0)
            growth[k] = 0.0
        else:
            root = np.sqrt(complex((-1.0 + 1j * np.sqrt(-disc)) / 2.0))
            slow[k] = fast[k] = abs(root.imag)
            growth[k] = abs(root.real)
    return slow, fast, growth


def main():
    print_jupiter_table()
    mus = np.linspace(0.0005, 0.05, 400)
    slow, fast, growth = routh_curves(mus)
    routh_limit = 0.5 * (1.0 - np.sqrt(23.0 / 27.0))
    plotting.plot_routh(mus, slow, fast, growth, routh_limit, "figures/routh_criterion.png")
    plotting.show()


if __name__ == "__main__":
    main()