# FILE: project/lucy_orbits.py
from pathlib import Path

import numpy as np
import rebound

from astrotools.trojans import plotting

TARGETS = [("Eurybates", "3548;"), ("Polymele", "15094;"), ("Leucus", "11351;"), ("Orus", "21900;"), ("Patroclus", "617;")] # lucy's trojans, L4 first; ";" = small body in horizons
PLANETS = ["Jupiter", "Saturn", "Uranus", "Neptune"]
DATE = "2026-12-01 00:00"
YEARS = 100 * 11.86 # 100 orbits, about 8 libration periods
SAMPLES = 12000 # one every 0.1 yr, about 120 per orbit
COLORS = {"Eurybates": plotting.L4_COLOR, "Polymele": plotting.L4_COLOR, "Leucus": plotting.L4_COLOR, "Orus": plotting.L4_COLOR, "Patroclus": plotting.L5_COLOR} # colored by swarm
VIEWS = {"Eurybates": (45.0, 95.0), "Polymele": (45.0, 95.0), "Leucus": (50.0, 100.0), "Orus": (45.0, 95.0), "Patroclus": (25.0, -65.0)} # (elevation, azimuth) in deg; L4 seen obliquely from above shows the banana, Patroclus low from outside L5 shows its tilt
START_FILE = Path(f"~/trojan_runs/starts/lucy_{DATE[:10]}.bin").expanduser() # horizons is only asked the first time
OUTFOLDER = "figures/lucy" # one figure per trojan


def starting_simulation(): # sun, giant planets and lucy's trojans from horizons on DATE
    if START_FILE.exists():
        return rebound.Simulation(str(START_FILE))
    sim = rebound.Simulation()
    sim.units = ("yr", "AU", "Msun")
    sim.add("Sun", date=DATE)
    for planet in PLANETS:
        sim.add(planet)
    for _, command in TARGETS:
        sim.add(command) # massless, horizons has no masses for these
    sim.N_active = 1 + len(PLANETS)
    sim.move_to_com()
    START_FILE.parent.mkdir(parents=True, exist_ok=True)
    sim.save_to_file(str(START_FILE))
    return sim


def rotating_frame(sim): # trojan positions with jupiter fixed at (1, 0, 0) and its orbit in the xy-plane
    sun, jupiter = sim.particles[0], sim.particles[1]
    r_j = np.array(jupiter.xyz) - np.array(sun.xyz)
    v_j = np.array(jupiter.vxyz) - np.array(sun.vxyz)
    x_hat = r_j / np.linalg.norm(r_j)
    z_hat = np.cross(r_j, v_j) # along jupiter's angular momentum
    z_hat /= np.linalg.norm(z_hat)
    y_hat = np.cross(z_hat, x_hat)
    first = 1 + len(PLANETS)
    r = np.array([sim.particles[first + k].xyz for k in range(len(TARGETS))]) - np.array(sun.xyz)
    return np.column_stack([r @ x_hat, r @ y_hat, r @ z_hat]) / np.linalg.norm(r_j) # units of jupiter's distance, so L4 and L5 stay put


def main():
    sim = starting_simulation()
    sim.integrator = "whfast"
    sim.dt = 0.01 # yr, about 1200 steps per jupiter orbit
    times = np.linspace(0.0, YEARS, SAMPLES)
    positions = np.empty((SAMPLES, len(TARGETS), 3))
    for j, t in enumerate(times):
        sim.integrate(t, exact_finish_time=0)
        positions[j] = rotating_frame(sim)
    for k, (name, _) in enumerate(TARGETS):
        swarm = 4 if positions[0, k, 1] > 0 else 5 # L4 is ahead of jupiter, +y
        path = (f"{name} (L{swarm})", *positions[:, k].T)
        plotting.plot_rotating_3d([path], f"{OUTFOLDER}/{name.lower()}.png", colors=[COLORS[name]], view=VIEWS[name], zoom=True)
    plotting.show()


if __name__ == "__main__":
    main()
