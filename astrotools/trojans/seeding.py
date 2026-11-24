import numpy as np


def add_trojan_swarms(sim, n_per_swarm, a, offset_range_deg, e_range, inc_deg, rng, jupiter_index=1): # L4 swarm then L5 swarm
    star = sim.particles[0]
    lam_j = sim.particles[jupiter_index].orbit(primary=star).l # jupiter's mean longitude, rad
    labels, offsets = [], []
    for swarm, sign in ((4, 1.0), (5, -1.0)): # L4 leads jupiter, L5 trails it
        for _ in range(n_per_swarm):
            offset = rng.uniform(*offset_range_deg) # *(30, 80) unpacks to uniform(30, 80)
            sim.add(
                a=a,
                e=rng.uniform(*e_range),
                inc=np.radians(rng.uniform(*inc_deg)),
                Omega=rng.uniform(0.0, 2.0 * np.pi),
                omega=rng.uniform(0.0, 2.0 * np.pi),
                l=lam_j + sign * np.radians(60.0 + offset), # lam = lam_J +- (60 + offset)
            )
            labels.append(swarm)
            offsets.append(offset)
    return np.array(labels), np.array(offsets) # one entry per particle added