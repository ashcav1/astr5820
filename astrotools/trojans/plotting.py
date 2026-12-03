import logging
import shutil
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from cycler import cycler
from matplotlib import animation, font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

# One palette for every figure on a black background: blue, orange, purple and white, all at least 3:1 against black.
# When two lines share a color they differ by marker and line style.
BACKGROUND = "#000000"
INK = "#f0efec" # titles, labels, legend text
SOFT_INK = "#c3c2b7" # tick labels
GREY = "#898781" # reference lines, like sigma = 0
GRID = "#2c2c2a"
AXIS = "#383835"
BLUE = "#3987e5"
ORANGE = "#d95926"
PURPLE = "#9085e9"
L4_COLOR = BLUE
L5_COLOR = ORANGE
OBSERVED_COLOR = INK
PASSING_COLOR = PURPLE # planet flyby, 1 jupiter mass
PASSING_HEAVY_COLOR = PURPLE # planet flyby, heavier planet, told apart by marker and line style
JUMP_COLOR = ORANGE # jumping jupiter after the warm start
JUMP_RESTART_COLOR = ORANGE # jumping jupiter restarted from the seeded state
GROWTH_COLOR = BLUE
PLANET_COLOR = PURPLE # the passing planet in orbit plots
SUN_COLOR = ORANGE
JUPITER_COLOR = INK
SWARM_COLORS = {4: L4_COLOR, 5: L5_COLOR}
MECHANISM_COLORS = [PASSING_COLOR, PASSING_HEAVY_COLOR, JUMP_COLOR, JUMP_RESTART_COLOR]
ORBIT_COLORS = [BLUE, ORANGE, PURPLE, INK, GREY]
TRACK_COLORS = [PURPLE, BLUE, ORANGE, INK, GREY] # single trojans
PALETTE_CMAP = LinearSegmentedColormap.from_list("project", [BLUE, PURPLE, ORANGE]) # for anything colored by a number
if "project" not in matplotlib.colormaps:
    matplotlib.colormaps.register(PALETTE_CMAP) # so the style can name it
MARKERS = ["s", "^", "D", "v", "P", "X", "h", "*"] # a second way to tell lines apart besides color
LAGRANGE_NAMES = ["L1", "L2", "L3", "L4", "L5"]
SHOW_FIGURES = True # False closes each figure after saving, for scripts that make many
TITLES = False # no figure or panel titles; the slide or caption says what a figure shows
TEX_ROOTS = [Path("/Library/TeX/Root"), *sorted(Path("/usr/local/texlive").glob("20*"))] # where MacTeX keeps its fonts


def latex_font(): # computer modern from the tex install (CMU Serif also has greek and degree signs), else matplotlib's cmr10
    names = ("cmunrm", "cmunbx", "cmunti", "cmunbi") # roman, bold, italic, bold italic
    paths = {(root / "texmf-dist/fonts/opentype/public/cm-unicode" / f"{name}.otf").resolve() for root in TEX_ROOTS for name in names}
    for path in paths: # a set, since /Library/TeX/Root links to one of the texlive years
        if path.exists():
            font_manager.fontManager.addfont(str(path))
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR) # CMU Serif's regular is listed as weight 500, so matplotlib warns on every label
    names = {font.name for font in font_manager.fontManager.ttflist}
    return "CMU Serif" if "CMU Serif" in names else "cmr10"


def use_project_style(): # black background and latex fonts everywhere, applied when this module is imported
    plt.rcParams.update(
        {
            "figure.facecolor": BACKGROUND,
            "axes.facecolor": BACKGROUND,
            "savefig.facecolor": BACKGROUND,
            "savefig.edgecolor": BACKGROUND,
            "figure.dpi": 120,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
            "font.size": 11,
            "font.family": "serif",
            "font.serif": [latex_font(), "DejaVu Serif"],
            "mathtext.fontset": "cm", # math in computer modern too
            "axes.formatter.use_mathtext": True, # tick labels as well
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.titlecolor": INK,
            "axes.edgecolor": AXIS,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.prop_cycle": cycler(color=ORBIT_COLORS),
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": SOFT_INK,
            "ytick.color": SOFT_INK,
            "lines.linewidth": 2.0,
            "legend.frameon": False,
            "legend.labelcolor": INK,
            "errorbar.capsize": 3,
            "image.cmap": "project",
            "animation.embed_limit": 100.0, # MB, so notebook animations aren't cut off
        }
    )


use_project_style()


def save(fig, filename): # makes the folder, saves with the black background, prints where it went
    path = Path(filename).expanduser()
    if not path.suffix:
        path = path.with_suffix(".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=fig.get_facecolor())
    if not SHOW_FIGURES:
        plt.close(fig)
    print("Saved", path)


def show():
    plt.show()


def series_colors(n): # fixed order, never cycled: past 8 lines everything is one color and the legend has to carry it
    if n <= len(ORBIT_COLORS):
        return ORBIT_COLORS[:n]
    return [GREY] * n


def time_axis(t): # times in yr, scaled to yr, kyr or Myr so the tick labels stay short
    t = np.asarray(t, dtype=float)
    span = np.nanmax(np.abs(t)) if t.size else 0.0
    if span >= 2.0e6:
        return t / 1.0e6, "Time (Myr)"
    if span >= 2.0e4:
        return t / 1.0e3, "Time (kyr)"
    return t, "Time (yr)"


def nothing_to_plot(what): # prints why a plot was skipped instead of failing
    print(f"Nothing to plot: {what}")
    return None, None


def add_title(ax, text, **options): # only drawn when TITLES is on
    if TITLES:
        ax.set_title(text, **options)


def black_3d(ax): # the 3d panes ignore rcParams
    ax.set_facecolor(BACKGROUND)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color(BACKGROUND)
        axis._axinfo["grid"]["color"] = GRID
        axis.line.set_color(AXIS)


def outside_legend(ax, handles=None): # legends always sit to the right of the axes, never on top of the data
    options = {"loc": "upper left", "bbox_to_anchor": (1.02, 1.0), "borderaxespad": 0.0, "fontsize": "small"}
    return ax.legend(handles=handles, **options) if handles is not None else ax.legend(**options)


def mark_system(ax, mu, points): # sun, planet and the five lagrange points, dimensionless rotating frame
    ax.scatter([-mu], [0.0], color=SUN_COLOR, s=80, zorder=5, label="Sun")
    ax.scatter([1.0 - mu], [0.0], color=JUPITER_COLOR, s=30, zorder=5, label="Planet")
    ax.scatter(points[:, 0], points[:, 1], color=GREY, marker="x", s=30, zorder=5, label="Lagrange points")
    for name, point in zip(LAGRANGE_NAMES, points):
        ax.annotate(name, point[:2], textcoords="offset points", xytext=(5, 5), fontsize=8, color=SOFT_INK)


def plot_zero_velocity(x, y, jacobi_grid, levels, titles, mu, points, filename):
    fig, axes = plt.subplots(1, len(levels), figsize=(4.0 * len(levels), 4.3), squeeze=False)
    axes = axes[0]
    for ax, c, title in zip(axes, levels, titles):
        ax.contourf(x, y, jacobi_grid, levels=[jacobi_grid.min(), c], colors=[AXIS]) # forbidden region
        ax.contour(x, y, jacobi_grid, levels=[c], colors=[SOFT_INK], linewidths=0.8)
        mark_system(ax, mu, points)
        ax.set_aspect("equal")
        add_title(ax, title, fontsize=9)
        ax.text(0.03, 0.97, f"$C = {c:.4f}$", transform=ax.transAxes, va="top", fontsize=9, color=SOFT_INK)
        ax.set_xlabel("$x$ [-]")
    axes[0].set_ylabel("$y$ [-]")
    save(fig, filename)
    return fig, axes


def plot_routh(mus, slow, fast, growth, routh_limit, filename):
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.plot(mus, slow, color=L4_COLOR, label="Libration frequency")
    ax.plot(mus, fast, color=L5_COLOR, label="Epicyclic frequency")
    ax.plot(mus, growth, color=JUMP_RESTART_COLOR, label="Growth rate")
    ax.axvline(routh_limit, color=GREY, linestyle="--", linewidth=1.2)
    ax.text(routh_limit + 0.0007, 0.42, f"Routh limit\n$\\mu = {routh_limit:.4f}$", color=SOFT_INK)
    ax.set_xlabel("Mass ratio $\\mu$")
    ax.set_ylabel("Rate (per unit time)")
    add_title(ax, "Routh stability criterion")
    outside_legend(ax)
    save(fig, filename)
    return fig, ax


def plot_rotating_orbits(paths, mu, points, filename): # paths = list of (label, x, y)
    fig, ax = plt.subplots(figsize=(6.0, 6.0))
    for (label, x, y), color in zip(paths, series_colors(len(paths))):
        ax.plot(x, y, color=color, linewidth=0.9, label=label)
    mark_system(ax, mu, points)
    ax.set_aspect("equal")
    ax.set_xlabel("$x$ [-]")
    ax.set_ylabel("$y$ [-]")
    outside_legend(ax)
    save(fig, filename)
    return fig, ax


def plot_orbits_about_point(paths, point, point_name, title, filename): # paths = list of (label, x, y, style)
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    for (label, x, y, style), color in zip(paths, series_colors(len(paths))):
        ax.plot(x, y, style, color=color, linewidth=1.2, label=label)
    ax.scatter([point[0]], [point[1]], color=GREY, s=30, zorder=5)
    ax.annotate(point_name, point[:2], textcoords="offset points", xytext=(5, 5), color=SOFT_INK)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("$x$ [-]")
    ax.set_ylabel("$y$ [-]")
    add_title(ax, title)
    outside_legend(ax)
    save(fig, filename)
    return fig, ax


def plot_convergence(histories, title, filename): # histories = list of (label, norms)
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    for (label, norms), color, marker in zip(histories, series_colors(len(histories)), MARKERS):
        ax.semilogy(np.arange(1, len(norms) + 1), norms, marker=marker, color=color, label=label)
    ax.set_xlabel("Iteration")
    ax.set_ylabel("$|F|$")
    add_title(ax, title)
    outside_legend(ax)
    save(fig, filename)
    return fig, ax


def plot_family(paths, jacobi_values, point, point_name, title, filename): # 3d, one color per jacobi constant
    fig = plt.figure(figsize=(7.0, 6.0))
    ax = fig.add_subplot(projection="3d")
    black_3d(ax)
    colormap = PALETTE_CMAP
    scale = plt.Normalize(min(jacobi_values), max(jacobi_values))
    for (x, y, z), jacobi in zip(paths, jacobi_values):
        ax.plot(x, y, z, color=colormap(scale(jacobi)), linewidth=0.8)
    ax.scatter([point[0]], [point[1]], [point[2]], color=GREY, s=30)
    ax.text(point[0], point[1], point[2], f"  {point_name}", color=SOFT_INK)
    in_plane = max(max(np.ptp(x), np.ptp(y)) for x, y, _ in paths) / 2.0
    height = max(np.abs(z).max() for _, _, z in paths)
    ax.set_zlim(-max(in_plane, height), max(in_plane, height))
    ax.set_aspect("equal")
    ax.locator_params(nbins=4)
    ax.set_xlabel("$x$ [-]")
    ax.set_ylabel("$y$ [-]")
    ax.set_zlabel("$z$ [-]")
    add_title(ax, title)
    fig.colorbar(plt.cm.ScalarMappable(norm=scale, cmap=colormap), ax=ax, label="Jacobi constant [-]", shrink=0.7, pad=0.12, format="%.6f")
    save(fig, filename)
    return fig, ax


def plot_family_periods(families, title, filename): # families = list of (label, jacobi, periods)
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    for (label, jacobi, periods), color, marker in zip(families, series_colors(len(families)), MARKERS):
        ax.plot(jacobi, periods, marker=marker, markersize=4, color=color, label=label)
    ax.set_yscale("log")
    ax.set_xlabel("Jacobi constant [-]")
    ax.set_ylabel("Period (yr)")
    add_title(ax, title)
    outside_legend(ax)
    save(fig, filename)
    return fig, ax


def plot_time_series(times, values, xlabel, ylabel, title, filename, color=L4_COLOR):
    fig, ax = plt.subplots(figsize=(7.0, 3.5))
    ax.plot(times, values, color=color)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    add_title(ax, title)
    save(fig, filename)
    return fig, ax


def plot_series(x, ys, labels, xlabel, ylabel, title, filename, logy=False, colors=None): # several lines on one axis
    colors = colors or series_colors(len(ys))
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    for y, label, color in zip(ys, labels, colors):
        ax.plot(x, y, color=color, label=label)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    add_title(ax, title)
    if len(ys) > 1:
        outside_legend(ax)
    save(fig, filename)
    return fig, ax


def plot_ratio_vs_inclination(rows, title, filename): # rows from compare.ratio_by_bin, one point per bin centre
    if not rows:
        return nothing_to_plot("no inclination bins")
    centres = [(low + high) / 2.0 for low, high, *_ in rows]
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    ax.errorbar(centres, [row[4] for row in rows], yerr=[row[5] for row in rows], fmt="o-", color=OBSERVED_COLOR, markersize=7)
    ax.set_xlabel("Proper inclination (deg)")
    ax.set_ylabel("$N_4/N_5$")
    add_title(ax, title)
    save(fig, filename)
    return fig, ax


def plot_inclination_histograms(l4_inclinations, l5_inclinations, filename):
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    bins = np.arange(0.0, 45.0, 2.5)
    # density=True so the shapes compare even though L4 has more objects
    ax.hist(l4_inclinations, bins=bins, density=True, histtype="step", color=L4_COLOR, linewidth=2, label="L4")
    ax.hist(l5_inclinations, bins=bins, density=True, histtype="step", color=L5_COLOR, linewidth=2, label="L5")
    ax.set_xlabel("Proper inclination (deg)")
    ax.set_ylabel("Fraction per degree")
    outside_legend(ax)
    save(fig, filename)
    return fig, ax


def plot_amplitude_histograms(l4_amplitudes, l5_amplitudes, title, filename): # libration amplitudes of the survivors in each swarm
    l4_amplitudes, l5_amplitudes = np.asarray(l4_amplitudes, dtype=float), np.asarray(l5_amplitudes, dtype=float)
    if l4_amplitudes.size + l5_amplitudes.size == 0:
        return nothing_to_plot("no amplitudes")
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    bins = np.arange(0.0, 92.5, 5.0)
    for amplitudes, swarm in ((l4_amplitudes, 4), (l5_amplitudes, 5)):
        if amplitudes.size:
            ax.hist(amplitudes, bins=bins, density=True, histtype="step", color=SWARM_COLORS[swarm], linewidth=2, label=f"L{swarm} ({amplitudes.size})")
    ax.set_xlabel("Libration amplitude (deg)")
    ax.set_ylabel("Fraction per degree")
    add_title(ax, title)
    outside_legend(ax)
    save(fig, filename)
    return fig, ax


def plot_model_comparison(observed_rows, models, filename, observed_label="Observed background"): # models = list of (label, centres, ratios, errors, color[, linestyle[, marker]])
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    centres = [(low + high) / 2.0 for low, high, *_ in observed_rows]
    ax.errorbar(
        centres, [r[4] for r in observed_rows], yerr=[r[5] for r in observed_rows],
        fmt="o-", color=OBSERVED_COLOR, markersize=7, label=observed_label,
    )
    for model, default_marker in zip(models, MARKERS):
        label, x, ratio, error, color, *style = model # optional line style and marker tell apart two models of one color
        linestyle = style[0] if style else "-"
        marker = style[1] if len(style) > 1 else default_marker
        if len(x): # skip a scan that hasn't been run yet
            ax.errorbar(x, ratio, yerr=error, marker=marker, linestyle=linestyle, color=color, markersize=7, label=label)
    ax.set_xlabel("Inclination (deg)")
    ax.set_ylabel("$N_4/N_5$")
    outside_legend(ax)
    save(fig, filename)
    return fig, ax


def plot_survival_by(table, column, bins, xlabel, title, filename): # fraction of each swarm's starters that survived, per bin of one column of tracks.trojan_table
    if table.empty or column not in table:
        return nothing_to_plot(f"no column {column}")
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    centres = [(low + high) / 2.0 for low, high in bins]
    for swarm, marker in ((4, "o"), (5, "s")):
        fractions, errors = [], []
        for low, high in bins:
            inside = table[(table["start_swarm"] == swarm) & (table[column] >= low) & (table[column] < high)]
            n = len(inside)
            p = np.mean(inside["fate"] == "survived") if n else np.nan
            fractions.append(p)
            errors.append(np.sqrt(p * (1.0 - p) / n) if n else np.nan) # binomial error
        ax.errorbar(centres, fractions, yerr=errors, fmt=marker + "-", color=SWARM_COLORS[swarm], markersize=6, label=f"L{swarm}")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Fraction that survived")
    add_title(ax, title)
    outside_legend(ax)
    save(fig, filename)
    return fig, ax


def plot_fates(table, title, filename): # how many trojans of each swarm ended each way
    if table.empty:
        return nothing_to_plot("an empty table")
    fates = ["survived", "switched", "not a tadpole", "removed during the jump", "removed"]
    fates = [fate for fate in fates if (table["fate"] == fate).any()]
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    x = np.arange(len(fates))
    for offset, swarm in ((-0.2, 4), (0.2, 5)):
        counts = [int(np.sum((table["start_swarm"] == swarm) & (table["fate"] == fate))) for fate in fates]
        bars = ax.bar(x + offset, counts, width=0.38, color=SWARM_COLORS[swarm], label=f"Started in L{swarm}")
        ax.bar_label(bars, color=SOFT_INK, fontsize=8, padding=2)
    ax.set_xticks(x, fates, fontsize=9)
    ax.set_ylabel("Trojans")
    add_title(ax, title)
    ax.grid(axis="x", visible=False)
    outside_legend(ax)
    save(fig, filename)
    return fig, ax


def track_colors(track): # one color per followed trojan, or by swarm once there are more than 5
    n = len(track["ids"])
    if n <= len(TRACK_COLORS):
        return TRACK_COLORS[:n], [f"id {i} (L{s})" for i, s in zip(track["ids"], track["start_swarm"])]
    return [SWARM_COLORS.get(int(s), GREY) for s in track["start_swarm"]], None


def swarm_handles(): # legend entries for "colored by starting swarm"
    return [Line2D([], [], marker="o", linestyle="", color=SWARM_COLORS[swarm], label=f"Started in L{swarm}") for swarm in (4, 5)]


def robust_limits(values, pad=0.1): # y limits that ignore the few points of a trojan being thrown out
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return None
    low, high = np.percentile(values, [1.0, 99.0])
    if high == low:
        return low - 1.0, high + 1.0
    return low - pad * (high - low), high + pad * (high - low)


def mark_rotating_frame(ax, track, index=None): # sun, jupiter, L4 and L5 in AU with jupiter on +x; returns them so a movie can move them
    r_j = track["jupiter_x"][index] if index is not None else np.nanmean(track["jupiter_x"])
    artists = {"sun": ax.scatter([0.0], [0.0], color=SUN_COLOR, s=80, zorder=5)}
    artists["jupiter"] = ax.scatter([r_j], [0.0], color=JUPITER_COLOR, s=40, zorder=5)
    for name, angle in (("L4", 60.0), ("L5", -60.0)):
        point = r_j * np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
        artists[name] = ax.scatter(*point, color=GREY, marker="x", s=40, zorder=5)
        artists[name + " label"] = ax.annotate(name, point, textcoords="offset points", xytext=(6, 6), color=SOFT_INK)
    return artists


def frame_handles(track): # legend entries for the sun, jupiter and the planet
    handles = [
        Line2D([], [], marker="o", linestyle="", color=SUN_COLOR, label="Sun"),
        Line2D([], [], marker="o", linestyle="", color=JUPITER_COLOR, label="Jupiter"),
    ]
    if np.isfinite(track["planet_x"]).any():
        handles.append(Line2D([], [], linestyle="--", color=PLANET_COLOR, label="Passing planet"))
    return handles


def rotating_axes(ax, limit, title): # equal axes in AU, jupiter on +x
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect("equal")
    ax.set_xlabel("$x$ (AU)")
    ax.set_ylabel("$y$ (AU)")
    add_title(ax, title)


def plot_tracks_rotating(track, title, filename, limit=8.0): # the followed trojans' paths in jupiter's rotating frame
    if not np.isfinite(track["x"]).any():
        return nothing_to_plot("the track has no positions")
    colors, labels = track_colors(track)
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    handles = []
    for k, color in enumerate(colors):
        line, = ax.plot(track["x"][:, k], track["y"][:, k], color=color, linewidth=0.8, alpha=1.0 if labels else 0.35)
        if labels:
            line.set_label(labels[k])
            handles.append(line)
    if np.isfinite(track["planet_x"]).any():
        ax.plot(track["planet_x"], track["planet_y"], "--", color=PLANET_COLOR, linewidth=1.2)
    mark_rotating_frame(ax, track)
    rotating_axes(ax, limit, title)
    outside_legend(ax, handles=(handles or swarm_handles()) + frame_handles(track))
    save(fig, filename)
    return fig, ax


def plot_track_elements(track, title, filename, zoom=True): # sigma, a, e and inclination against time; zoom=False also shows trojans flying off
    if not np.isfinite(track["sigma"]).any():
        return nothing_to_plot("the track has no samples")
    t, t_label = time_axis(track["t"])
    colors, labels = track_colors(track)
    fig, axes = plt.subplots(4, 1, figsize=(8.0, 9.0), sharex=True)
    names = [("sigma", "$\\sigma$ (deg)"), ("a", "$a$ (AU)"), ("e", "$e$"), ("inc", "Inclination (deg)")]
    for ax, (name, ylabel) in zip(axes, names):
        for k, color in enumerate(colors):
            ax.plot(t, track[name][:, k], color=color, linewidth=0.8, alpha=1.0 if labels else 0.35, label=labels[k] if labels else None)
        ax.set_ylabel(ylabel)
        if zoom and name != "sigma":
            limits = robust_limits(np.append(track[name], track["jupiter_a"]) if name == "a" else track[name])
            if limits:
                ax.set_ylim(*limits)
    for level in (-180.0, 0.0, 180.0):
        axes[0].axhline(level, color=GREY, linestyle="--", linewidth=1.0)
    axes[0].set_ylim(-190.0, 190.0)
    axes[1].plot(t, track["jupiter_a"], "--", color=GREY, linewidth=1.2, label="Jupiter")
    axes[-1].set_xlabel(t_label)
    add_title(axes[0], title)
    handles = axes[1].get_legend_handles_labels()[0] if labels else swarm_handles() + [axes[1].get_lines()[-1]]
    outside_legend(axes[0], handles=handles)
    save(fig, filename)
    return fig, axes


def plot_sigma_tracks(track, title, filename): # just sigma against time
    if not np.isfinite(track["sigma"]).any():
        return nothing_to_plot("the track has no samples")
    t, t_label = time_axis(track["t"])
    colors, labels = track_colors(track)
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for k, color in enumerate(colors):
        ax.plot(t, track["sigma"][:, k], ".-", markersize=3, color=color, linewidth=0.8, alpha=1.0 if labels else 0.35, label=labels[k] if labels else None)
    for level in (-180.0, 0.0, 180.0):
        ax.axhline(level, color=GREY, linestyle="--", linewidth=1.0)
    ax.set_ylim(-190.0, 190.0)
    ax.set_xlabel(t_label)
    ax.set_ylabel("$\\sigma$ (deg)")
    add_title(ax, title)
    outside_legend(ax, handles=None if labels else swarm_handles())
    save(fig, filename)
    return fig, ax


def plot_swarm_snapshot(track, index, title, filename, limit=8.0): # every followed trojan at one sample, colored by starting swarm
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    for swarm in (4, 5):
        mine = track["start_swarm"] == swarm
        ax.scatter(track["x"][index, mine], track["y"][index, mine], s=4, color=SWARM_COLORS[swarm])
    mark_rotating_frame(ax, track, index)
    if np.isfinite(track["planet_x"][index]):
        ax.plot(track["planet_x"][: index + 1], track["planet_y"][: index + 1], "--", color=PLANET_COLOR, linewidth=1.2)
        ax.scatter(track["planet_x"][index], track["planet_y"][index], s=60, color=PLANET_COLOR, zorder=6)
    t, t_label = time_axis(track["t"])
    unit = t_label.split("(")[1][:-1] # yr, kyr or Myr
    rotating_axes(ax, limit, title)
    ax.text(0.02, 0.97, f"$t = {t[index]:.4g}$ {unit}", transform=ax.transAxes, va="top", color=INK)
    outside_legend(ax, handles=swarm_handles() + frame_handles(track))
    save(fig, filename)
    return fig, ax


def animate_tracks(track, title, filename, trail=40, fps=30, limit=8.0): # rotating-frame movie, .mp4 with ffmpeg or .gif without
    n_frames = len(track["t"])
    if n_frames == 0:
        return nothing_to_plot("no frames")
    colors, labels = track_colors(track)
    t, t_label = time_axis(track["t"])
    unit = t_label.split("(")[1][:-1] # yr, kyr or Myr
    fig, ax = plt.subplots(figsize=(9.0, 6.5))
    frame = mark_rotating_frame(ax, track, 0)
    rotating_axes(ax, limit, title)
    outside_legend(ax, handles=(swarm_handles() if not labels else [Line2D([], [], marker="o", linestyle="", color=c, label=l) for c, l in zip(colors, labels)]) + frame_handles(track))
    fig.subplots_adjust(right=0.72) # movies can't use the tight bounding box, so leave room for the legend
    dots = ax.scatter(track["x"][0], track["y"][0], s=10 if labels else 3, c=colors, zorder=6)
    trails = [ax.plot([], [], color=color, linewidth=0.8, alpha=0.6)[0] for color in colors] if len(colors) <= 50 else []
    planet_path, = ax.plot([], [], "--", color=PLANET_COLOR, linewidth=1.0)
    planet = ax.scatter([np.nan], [np.nan], s=60, color=PLANET_COLOR, zorder=7)
    clock = ax.text(0.02, 0.97, "", transform=ax.transAxes, va="top", color=INK)

    def draw(j):
        dots.set_offsets(np.column_stack([track["x"][j], track["y"][j]]))
        start = max(0, j - trail)
        for k, line in enumerate(trails):
            line.set_data(track["x"][start:j + 1, k], track["y"][start:j + 1, k])
        r_j = track["jupiter_x"][j] # jupiter, and L4 and L5 with it, move during a jump
        frame["jupiter"].set_offsets([[r_j, 0.0]])
        for name, angle in (("L4", 60.0), ("L5", -60.0)):
            point = r_j * np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
            frame[name].set_offsets([point])
            frame[name + " label"].xy = point
        planet_path.set_data(track["planet_x"][: j + 1], track["planet_y"][: j + 1])
        planet.set_offsets([[track["planet_x"][j], track["planet_y"][j]]])
        clock.set_text(f"$t = {t[j]:.4g}$ {unit}")
        return [dots, planet, planet_path, clock, frame["jupiter"], frame["L4"], frame["L5"], frame["L4 label"], frame["L5 label"], *trails]

    movie = animation.FuncAnimation(fig, draw, frames=n_frames, interval=1000.0 / fps, blit=True)
    path = Path(filename).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".mp4" and not shutil.which("ffmpeg"):
        path = path.with_suffix(".gif")
        print("No ffmpeg, saving a gif instead")
    writer = animation.FFMpegWriter(fps=fps) if path.suffix == ".mp4" else animation.PillowWriter(fps=fps)
    movie.save(path, writer=writer, savefig_kwargs={"facecolor": BACKGROUND})
    if not SHOW_FIGURES:
        plt.close(fig)
    print("Saved", path)
    return fig, movie


def plot_rotating_3d(paths, filename, colors=None, view=(26.0, -62.0), zoom=False): # paths = list of (label, x, y, z) in units of jupiter's distance, jupiter on +x; zoom=True frames just the paths
    fig = plt.figure(figsize=(8.0, 6.5))
    ax = fig.add_subplot(projection="3d")
    black_3d(ax)
    colors = colors or (TRACK_COLORS if len(paths) <= len(TRACK_COLORS) else series_colors(len(paths)))
    for (label, x, y, z), color in zip(paths, colors):
        ax.plot(x, y, z, color=color, linewidth=0.35 if zoom else 0.7, label=label)
    points = np.concatenate([np.column_stack(path[1:]) for path in paths])
    if zoom: # a box around the paths, same scale on every axis
        centre = (points.max(axis=0) + points.min(axis=0)) / 2.0
        half = (points.max(axis=0) - points.min(axis=0)).max() / 2.0 * 1.05
        low, high = centre - half, centre + half
        low[2], high[2] = centre[2] - np.abs(points[:, 2] - centre[2]).max() * 1.05, centre[2] + np.abs(points[:, 2] - centre[2]).max() * 1.05
    else:
        ax.scatter([0.0], [0.0], [0.0], color=SUN_COLOR, s=60, depthshade=False, label="Sun")
        ax.scatter([1.0], [0.0], [0.0], color=JUPITER_COLOR, s=25, depthshade=False, label="Jupiter")
        height = np.abs(points[:, 2]).max()
        low, high = np.array([-1.1, -1.1, -height]), np.array([1.1, 1.1, height])
    for name, angle in (("L4", 60.0), ("L5", -60.0)):
        point = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle)), 0.0])
        if np.all((point >= low) & (point <= high)): # only the points inside the box
            ax.scatter(*point, color=INK, marker="x", s=40, depthshade=False, zorder=10)
            ax.text(*point, f"  {name}", color=INK)
    ax.set_xlim(low[0], high[0])
    ax.set_ylim(low[1], high[1])
    ax.set_zlim(low[2], high[2])
    ax.set_aspect("equal")
    ax.view_init(*view)
    ax.locator_params(nbins=4)
    ax.set_xlabel("$x/r_J$")
    ax.set_ylabel("$y/r_J$")
    ax.set_zlabel("$z/r_J$")
    outside_legend(ax)
    save(fig, filename)
    return fig, ax


def plot_flyby_path(planet_x, planet_y, r_jupiter, mu, filename, limit=10.0): # top-down view of a passing planet in jupiter's rotating frame, AU, sun at 0 and jupiter on +x
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    angle = np.linspace(0.0, 2.0 * np.pi, 400)
    ax.plot(r_jupiter * np.cos(angle), r_jupiter * np.sin(angle), ":", color=GREY, linewidth=1.0) # jupiter's orbit
    ax.plot(planet_x, planet_y, color=PLANET_COLOR, linewidth=2.0, label="Passing planet")
    inside = np.flatnonzero(np.hypot(planet_x, planet_y) < 0.8 * limit)
    for k in (inside[len(inside) // 4], inside[3 * len(inside) // 4]) if inside.size > 8 else ():
        ax.annotate("", xy=(planet_x[k + 1], planet_y[k + 1]), xytext=(planet_x[k], planet_y[k]),
                    arrowprops={"arrowstyle": "-|>", "color": PLANET_COLOR, "lw": 2.0, "mutation_scale": 18}) # direction of travel
    ax.scatter([0.0], [0.0], color=SUN_COLOR, s=110, zorder=5, label="Sun")
    ax.scatter([r_jupiter], [0.0], color=JUPITER_COLOR, s=45, zorder=5, label="Jupiter")
    hill = r_jupiter * (mu / 3.0) ** (1.0 / 3.0)
    points = {"L1": (r_jupiter - hill, 0.0), "L2": (r_jupiter + hill, 0.0), "L3": (-r_jupiter, 0.0),
              "L4": (r_jupiter * 0.5, r_jupiter * np.sqrt(3.0) / 2.0), "L5": (r_jupiter * 0.5, -r_jupiter * np.sqrt(3.0) / 2.0)}
    ax.scatter([p[0] for p in points.values()], [p[1] for p in points.values()], marker="x", color=INK, s=45, zorder=6, label="Lagrange points")
    for name, (x, y) in points.items():
        if name in ("L1", "L2"):
            continue # too close to jupiter to label at this scale
        ax.annotate(name, (x, y), textcoords="offset points", xytext=(7, 7), color=INK)
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect("equal")
    ax.set_xlabel("$x$ (AU)")
    ax.set_ylabel("$y$ (AU)")
    outside_legend(ax)
    save(fig, filename)
    return fig, ax
