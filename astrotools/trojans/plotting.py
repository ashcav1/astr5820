from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

L4_COLOR = "#2a78d6"
L5_COLOR = "#eb6834"
OBSERVED_COLOR = "#0b0b0b"
JUMP_COLOR = "#1baf7a"
PASSING_COLOR = "#6250d6"
GROWTH_COLOR = "#e87ba4"
GREY = "#9a9994"
SUN_COLOR = "#eda100"
ORBIT_COLORS = [L4_COLOR, JUMP_COLOR, L5_COLOR, PASSING_COLOR, GROWTH_COLOR]
LAGRANGE_NAMES = ["L1", "L2", "L3", "L4", "L5"]
SHOW_FIGURES = True


def use_project_style():
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#e6e5e1",
            "grid.linewidth": 0.8,
            "lines.linewidth": 2.0,
            "legend.frameon": False,
        }
    )


def save(fig, filename):
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    if not SHOW_FIGURES:
        plt.close(fig)
    print("Saved", path)


def show():
    plt.show()


def mark_system(ax, mu, points):
    ax.scatter([-mu], [0.0], color=SUN_COLOR, s=80, zorder=5, label="Sun")
    ax.scatter([1.0 - mu], [0.0], color=GREY, s=30, zorder=5, label="Planet")
    ax.scatter(points[:, 0], points[:, 1], color=PASSING_COLOR, s=25, zorder=5, label="Lagrange points")
    for name, point in zip(LAGRANGE_NAMES, points):
        ax.annotate(name, point[:2], textcoords="offset points", xytext=(5, 5), fontsize=8)


def plot_zero_velocity(x, y, jacobi_grid, levels, titles, mu, points, filename):
    use_project_style()
    fig, axes = plt.subplots(1, len(levels), figsize=(4.0 * len(levels), 4.3))
    for ax, c, title in zip(axes, levels, titles):
        ax.contourf(x, y, jacobi_grid, levels=[jacobi_grid.min(), c], colors=["#d9d8d3"])
        ax.contour(x, y, jacobi_grid, levels=[c], colors=[GREY], linewidths=0.8)
        mark_system(ax, mu, points)
        ax.set_aspect("equal")
        ax.set_title(f"{title}\nC = {c:.4f}", fontsize=9)
        ax.set_xlabel("x [-]")
    axes[0].set_ylabel("y [-]")
    save(fig, filename)

def plot_routh(mus, slow, fast, growth, routh_limit, filename):
    use_project_style()
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.plot(mus, slow, color=L4_COLOR, label="Libration frequency")
    ax.plot(mus, fast, color=L5_COLOR, label="Epicyclic frequency")
    ax.plot(mus, growth, color=JUMP_COLOR, label="Growth rate")
    ax.axvline(routh_limit, color=GREY, linestyle="--", linewidth=1.2)
    ax.text(routh_limit + 0.0007, 0.42, f"Routh limit\n$\\mu$ = {routh_limit:.4f}", color="#52514e")
    ax.set_xlabel("Mass ratio $\\mu$")
    ax.set_ylabel("Rate (per unit time)")
    ax.set_title("Routh stability criterion")
    ax.legend(loc="center left")
    save(fig, filename)

def plot_rotating_orbits(paths, mu, points, filename):
    use_project_style()
    fig, ax = plt.subplots(figsize=(6.0, 6.0))
    for (label, x, y), color in zip(paths, ORBIT_COLORS):
        ax.plot(x, y, color=color, linewidth=0.9, label=label)
    mark_system(ax, mu, points)
    ax.set_aspect("equal")
    ax.set_xlabel("x [-]")
    ax.set_ylabel("y [-]")
  
    ax.legend(loc="right", fontsize=9)
    save(fig, filename)


def plot_orbits_about_point(paths, point, point_name, title, filename):
    use_project_style()
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    for (label, x, y, style), color in zip(paths, ORBIT_COLORS):
        ax.plot(x, y, style, color=color, linewidth=1.2, label=label)
    ax.scatter([point[0]], [point[1]], color=GREY, s=30, zorder=5)
    ax.annotate(point_name, point[:2], textcoords="offset points", xytext=(5, 5))
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x [-]")
    ax.set_ylabel("y [-]")
    ax.set_title(title)
    ax.legend()
    save(fig, filename)


def plot_convergence(histories, title, filename):
    use_project_style()
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    for (label, norms), color in zip(histories, ORBIT_COLORS):
        ax.semilogy(np.arange(1, len(norms) + 1), norms, "o-", color=color, label=label)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("|F|")
    ax.set_title(title)
    ax.legend()
    save(fig, filename)


def plot_family(paths, jacobi_values, point, point_name, title, filename):
    use_project_style()
    fig = plt.figure(figsize=(7.0, 6.0))
    ax = fig.add_subplot(projection="3d")
    colormap = plt.get_cmap("viridis")
    scale = plt.Normalize(min(jacobi_values), max(jacobi_values))
    for (x, y, z), jacobi in zip(paths, jacobi_values):
        ax.plot(x, y, z, color=colormap(scale(jacobi)), linewidth=0.8)
    ax.scatter([point[0]], [point[1]], [point[2]], color=GREY, s=30)
    ax.text(point[0], point[1], point[2], f"  {point_name}")
    in_plane = max(max(np.ptp(x), np.ptp(y)) for x, y, _ in paths) / 2.0
    height = max(np.abs(z).max() for _, _, z in paths)
    ax.set_zlim(-max(in_plane, height), max(in_plane, height))
    ax.set_aspect("equal")
    ax.locator_params(nbins=4)
    ax.set_xlabel("x [-]")
    ax.set_ylabel("y [-]")
    ax.set_zlabel("z [-]")
    ax.set_title(title)
    fig.colorbar(plt.cm.ScalarMappable(norm=scale, cmap=colormap), ax=ax, label="Jacobi constant [-]", shrink=0.7, pad=0.12, format="%.5f")
    save(fig, filename)


def plot_family_periods(families, title, filename):
    use_project_style()
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    for (label, jacobi, periods), color in zip(families, ORBIT_COLORS):
        ax.plot(jacobi, periods, ".-", color=color, label=label)
    ax.set_yscale("log")
    ax.set_xlabel("Jacobi constant [-]")
    ax.set_ylabel("Period (yr)")
    ax.set_title(title)
    ax.legend()
    save(fig, filename)


def plot_time_series(times, values, xlabel, ylabel, title, filename):
    use_project_style()
    fig, ax = plt.subplots(figsize=(7.0, 3.5))
    ax.plot(times, values, color=L4_COLOR)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    save(fig, filename)

def plot_ratio_vs_inclination(rows, title, filename): # rows from compare.ratio_by_bin, one point per bin centre
    use_project_style()
    centres = [(low + high) / 2.0 for low, high, *_ in rows]
    ratios = [row[4] for row in rows]
    errors = [row[5] for row in rows]
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.axhline(1.0, color=GREY, linestyle="--", linewidth=1.2) # equal swarms
    ax.errorbar(centres, ratios, yerr=errors, fmt="o-", color=OBSERVED_COLOR, capsize=3, markersize=7)
    ax.set_xlabel("Proper inclination (deg)")
    ax.set_ylabel("N4 / N5")
    ax.set_title(title)
    save(fig, filename)


def plot_inclination_histograms(l4_inclinations, l5_inclinations, filename):
    use_project_style()
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    bins = np.arange(0.0, 45.0, 2.5)
    # density=True so the shapes compare even though L4 has more objects
    ax.hist(l4_inclinations, bins=bins, density=True, histtype="step", color=L4_COLOR, linewidth=2, label="L4")
    ax.hist(l5_inclinations, bins=bins, density=True, histtype="step", color=L5_COLOR, linewidth=2, label="L5")
    ax.set_xlabel("Proper inclination (deg)")
    ax.set_ylabel("Fraction per degree")
    ax.set_title("L4 is flatter than L5")
    ax.legend()
    save(fig, filename)