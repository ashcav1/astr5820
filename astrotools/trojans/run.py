import numpy as np

from astrotools.trojans import diagnostics as dg


def sample_particles(sim, planet_index=1): # planet's lam, then lam, a, e, inc (rad) of every test particle
    star = sim.particles[0]
    lam_p = sim.particles[planet_index].orbit(primary=star).l
    n = sim.N - sim.N_active # test particles come after the massive bodies
    lam, a, e, inc = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    for k, i in enumerate(range(sim.N_active, sim.N)):
        orbit = sim.particles[i].orbit(primary=star)
        lam[k], a[k], e[k], inc[k] = orbit.l, orbit.a, orbit.e, orbit.inc
    return lam_p, lam, a, e, inc


def remove_lost(sim, ids, r_min=2.0, r_max=30.0): # removes test particles outside r_min..r_max AU from the star
    star = sim.particles[0]
    keep = np.ones(len(ids), dtype=bool)
    for k in range(len(ids) - 1, -1, -1): # backwards, removing one shifts everything after it
        p = sim.particles[sim.N_active + k]
        r2 = (p.x - star.x) ** 2 + (p.y - star.y) ** 2 + (p.z - star.z) ** 2 # distance squared, no sqrt needed
        if r2 > r_max**2 or r2 < r_min**2:
            sim.remove(sim.N_active + k)
            keep[k] = False
    return ids[keep] # ids[k] is always the particle at N_active + k


def integrate_and_prune(sim, ids, t_end, check_every=1000.0, r_min=2.0, r_max=30.0): # integrate to t_end, pruning every check_every yr
    while sim.t < t_end - 1e-9:
        sim.integrate(min(sim.t + check_every, t_end), exact_finish_time=0) # keeps the fixed step, stops just past t
        ids = remove_lost(sim, ids, r_min, r_max)
    return ids


def measure_tadpoles(sim, ids, window=2000.0, n_samples=200, planet_index=1): # samples sigma over the window and classifies every particle
    times = np.linspace(sim.t + window / n_samples, sim.t + window, n_samples)
    n = len(ids)
    sigma = np.empty((n_samples, n)) # row = sample time, column = particle
    a, e, inc = np.empty((n_samples, n)), np.empty((n_samples, n)), np.empty((n_samples, n))
    for j, t in enumerate(times):
        sim.integrate(t, exact_finish_time=0)
        lam_p, lam, a[j], e[j], inc[j] = sample_particles(sim, planet_index)
        sigma[j] = dg.resonant_angle(lam, lam_p)
    swarm = np.array([dg.classify_tadpole(sigma[:, k]) for k in range(n)], dtype=int) # 4, 5 or 0
    amplitude = np.array([dg.libration_amplitude(sigma[:, k]) for k in range(n)])
    return {
        "ids": ids,
        "swarm": swarm,
        "amplitude": amplitude,
        "a": a.mean(axis=0), # mean over the window for each particle
        "e": e.mean(axis=0),
        "inc": np.degrees(inc.mean(axis=0)),
    }


def keep_only(sim, ids, wanted): # removes every test particle whose id isn't in wanted
    wanted = set(int(w) for w in wanted)
    keep = np.ones(len(ids), dtype=bool)
    for k in range(len(ids) - 1, -1, -1):
        if int(ids[k]) not in wanted:
            sim.remove(sim.N_active + k)
            keep[k] = False
    return ids[keep]