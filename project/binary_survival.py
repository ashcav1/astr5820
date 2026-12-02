from pathlib import Path

import numpy as np

KM_PER_AU = 1.495978707e8
M_BINARY_KG = 1.2e18 # patroclus + menoetius
M_JUPITER_KG = 1.898e27


def disruption_distance_au(separation_km, planet_mass_jupiters=1.0): # q < (3 m_planet / m_binary)^(1/3) a_B
    factor = (3.0 * planet_mass_jupiters * M_JUPITER_KG / M_BINARY_KG) ** (1.0 / 3.0) # about 1680 for jupiter
    return factor * separation_km / KM_PER_AU


def report(path, separations_km=(680.0, 1500.0, 5000.0)): # did any L5 survivor pass close enough to break a binary?
    with np.load(path) as result:
        closest = result["closest"] # lines up with ids_start
        start_swarm = result["start_swarm"]
        ids_start = result["ids_start"]
        survivors = result["ids"][result["swarm"] == 5] # still L5 trojans at the end
    was_l5 = start_swarm == 5
    survived = np.isin(ids_start, survivors) # also lines up with closest
    print(f"{Path(path).name}: {was_l5.sum()} began in L5, {(survived & was_l5).sum()} are still L5 Trojans")
    print(f"closest approach among L5 survivors: minimum {closest[survived & was_l5].min():.4f} AU, median {np.median(closest[survived & was_l5]):.3f} AU")
    for separation in separations_km:
        limit = disruption_distance_au(separation)
        fraction = np.mean(closest[survived & was_l5] < limit) # mean of True/False = fraction True
        print(f"separation {separation:6.0f} km: disrupted inside {limit:.4f} AU, fraction of survivors affected {fraction:.4f}")


if __name__ == "__main__":
    for file in sorted(Path("~/trojan_runs").expanduser().glob("passing_*seed*.npz")):
        report(file)