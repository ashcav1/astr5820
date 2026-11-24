import time

import numpy as np
import rebound

from astrotools.trojans import run as rn
from astrotools.trojans import seeding

begin = time.perf_counter()
sim = rebound.Simulation()
sim.units = ("yr", "AU", "Msun")
sim.add(m=1.0)
sim.add(m=9.54e-4, a=5.2, e=0.05)
sim.N_active = sim.N # sun and jupiter have mass, everything added after is a test particle
sim.testparticle_type = 0 # test particles don't pull on anything
sim.integrator = "mercurius"
sim.dt = 0.5 # yr

rng = np.random.default_rng(1) # fixed seed, same particles every time
labels, offsets = seeding.add_trojan_swarms(sim, 50, 5.2, (0.0, 80.0), (0.0, 0.1), (0.0, 10.0), rng)
sim.move_to_com()
ids = np.arange(labels.size) # my own record of who is who
print("Started with", (labels == 4).sum(), "in L4 and", (labels == 5).sum(), "in L5")

ids = rn.integrate_and_prune(sim, ids, 10000.0)
print("Still in the simulation after 10,000 yr:", ids.size)

result = rn.measure_tadpoles(sim, ids)
for swarm in (4, 5):
    kept = result["swarm"] == swarm
    print(f"L{swarm} tadpoles: {kept.sum()}, median amplitude {np.median(result['amplitude'][kept]):.1f} deg")
librating = result["ids"][result["swarm"] > 0]
for low, high in [(0, 40), (40, 60), (60, 80)]: # how survival depends on the starting offset
    started = (offsets >= low) & (offsets < high)
    kept = np.isin(np.nonzero(started)[0], librating)
    print(f"Offset {low:2d}-{high:2d} deg: {kept.sum():3d} of {started.sum():3d} still Trojans")
print(f"Took {time.perf_counter() - begin:.1f} s")