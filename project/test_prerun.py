import numpy as np
from astrotools.trojans import scenarios as sc
from astrotools.trojans import seeding
from astrotools.trojans import run as rn

cfg = sc.RunConfig("jump", seed=1) # the published setup, 500 kept per swarm

# 1. the seeding, the first lines of start_swarms
rng = np.random.default_rng(cfg.seed)
sim = sc.sun_jupiter(e_jup=0.05, inc_jup_deg=1.3)
labels, offsets = seeding.add_trojan_swarms(sim, 12 * cfg.n_per_swarm, 5.2, (30.0, 80.0), (0.0, 0.3), (0.01, 0.01), rng)
sim.move_to_com()
ids = np.arange(labels.size)
print("seeded", labels.size, "Trojans, t =", sim.t)

# 2. the prerun, one call
prerun = rn.measure_tadpoles(sim, ids, window=2000.0)
print("after the prerun: t =", sim.t, "and", len(prerun["ids"]), "Trojans still in the simulation")

# 3. who passes, by swarm and by 5 deg offset band
edges = np.linspace(30.0, 80.0, 11)
for swarm in (4, 5):
    seeded_here = labels == swarm
    passed = seeded_here & (prerun["swarm"] == swarm) # prerun["ids"] is still 0 to 11999, so these line up
    print(f"L{swarm}: {passed.sum()} of {seeded_here.sum()} still tadpoles in L{swarm}, {np.sum(seeded_here & (prerun['swarm'] == 0))} not tadpoles")
    seeded_counts = [int(np.sum(seeded_here & (offsets >= lo) & (offsets < hi))) for lo, hi in zip(edges[:-1], edges[1:])]
    passed_counts = [int(np.sum(passed & (offsets >= lo) & (offsets < hi))) for lo, hi in zip(edges[:-1], edges[1:])]
    print("   seeded per band:", seeded_counts)
    print("   passed per band:", passed_counts)

    import matplotlib.pyplot as plt
from astrotools.trojans import diagnostics as dg
from astrotools.trojans import plotting

passed4 = np.nonzero((labels == 4) & (prerun["swarm"] == 4))[0]
failed4 = np.nonzero((labels == 4) & (prerun["swarm"] == 0))[0]
pick = [passed4[0], failed4[0]]
print("watching ids", [int(i) for i in pick], "with offsets", offsets[pick].round(1))

rng = np.random.default_rng(cfg.seed) # seed again: same seed, same Trojans, back at t = 0
sim = sc.sun_jupiter(e_jup=0.05, inc_jup_deg=1.3)
seeding.add_trojan_swarms(sim, 12 * cfg.n_per_swarm, 5.2, (30.0, 80.0), (0.0, 0.3), (0.01, 0.01), rng)
sim.move_to_com()
rn.keep_only(sim, np.arange(labels.size), pick) # just these two
times = np.linspace(10.0, 2000.0, 200) # the same 200 samples measure_tadpoles takes
sigma = np.empty((times.size, 2))
for j, t in enumerate(times):
    sim.integrate(t, exact_finish_time=0)
    lam_j, lam, *_ = rn.sample_particles(sim)
    sigma[j] = dg.resonant_angle(lam, lam_j)
print("classified as", dg.classify_tadpole(sigma[:, 0]), "and", dg.classify_tadpole(sigma[:, 1]))

fig, ax = plt.subplots(figsize=(7.5, 3.5))
ax.plot(times, sigma[:, 0], ".-", color=plotting.TRACK_COLORS[0], label=f"id {pick[0]}, passes")
ax.plot(times, sigma[:, 1], ".-", color=plotting.TRACK_COLORS[1], label=f"id {pick[1]}, fails")
for level in (0.0, 180.0):
    ax.axhline(level, color=plotting.GREY, linestyle="--", linewidth=1.2)
ax.set_xlabel("Years into the prerun")
ax.set_ylabel("σ (deg)")
ax.set_title("What classify_tadpole sees")
plotting.outside_legend(ax)
plotting.save(fig, "figures/prerun_pass_and_fail.png")