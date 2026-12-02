import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import rebound
import reboundx

from astrotools.trojans import run as rn
from astrotools.trojans import seeding

M_JUPITER = 9.54e-4 # Msun
M_EARTH = 3.003e-6 # Msun


@dataclass
class RunConfig: # every setting of one run, saved next to its results
    scenario: str # control, jump, passing or growth
    seed: int = 1
    n_per_swarm: int = 500 # trojans kept in each swarm
    offset_min: float = 30.0 # starting offset from L4/L5, deg
    offset_max: float = 80.0
    inc_min: float = 0.01 # starting inclination range, deg
    inc_max: float = 0.01
    t_end: float = 1.0e6 # yr
    e_jupiter: float = 0.05
    delta_a: float = 0.5 # jump size, AU
    tau: float = 1000.0 # jump timescale, yr
    planet_mass: float = 1.0 # passing planet, jupiter masses
    planet_d: float = 13.0 # passing planet starts at y = -d * 5.2 AU, sets the perihelion
    planet_theta: float = 330.0 # deg, aims the passage at L5
    planet_inc: float = 0.0 # passing planet inclination, deg
    track: str = "inward" # growth track: inward, insitu or outward
    n_per_ring: int = 1000 # growth disk particles per 0.5 AU ring
    outdir: str = "~/trojan_runs"
    label: str = "run" # my name for the run, goes in the file names


def sun_jupiter(e_jup=0.05, inc_jup_deg=1.3, mass=M_JUPITER, a=5.2): # sun + one planet, ready for test particles
    sim = rebound.Simulation()
    sim.units = ("yr", "AU", "Msun") # G = 4 pi^2
    sim.add(m=1.0)
    sim.add(m=mass, a=a, e=e_jup, inc=np.radians(inc_jup_deg))
    sim.N_active = sim.N # everything so far has mass, anything added later is a test particle
    sim.testparticle_type = 0 # test particles don't pull on anything
    sim.integrator = "mercurius" # symplectic, switches to ias15 during close encounters
    sim.dt = 0.5 # yr, about 1/24 of jupiter's orbit
    return sim


def start_swarms(cfg, e_jup, inc_jup_deg, prerun=2000.0, factor=12, n_offset_bins=10): # li et al 2023a seeding
    rng = np.random.default_rng(cfg.seed) # same seed = same particles
    sim = sun_jupiter(e_jup=e_jup, inc_jup_deg=inc_jup_deg)
    # seed 12x more than needed
    labels, offsets = seeding.add_trojan_swarms(
        sim,
        factor * cfg.n_per_swarm,
        5.2,
        (cfg.offset_min, cfg.offset_max),
        (0.0, 0.3),
        (cfg.inc_min, cfg.inc_max),
        rng,
    )
    sim.move_to_com()
    ids = np.arange(labels.size)
    # run 2000 yr and see who is actually librating
    prerun_result = rn.measure_tadpoles(sim, ids, window=prerun)
    still_there = prerun_result["ids"]
    edges = np.linspace(cfg.offset_min, cfg.offset_max, n_offset_bins + 1)
    per_bin = cfg.n_per_swarm // n_offset_bins
    chosen = []
    for swarm in (4, 5):
        # still a tadpole, in the swarm it started in
        good = still_there[(prerun_result["swarm"] == swarm) & (labels[still_there] == swarm)]
        for low, high in zip(edges[:-1], edges[1:]):
            pool = good[(offsets[good] >= low) & (offsets[good] < high)]
            if pool.size < per_bin:
                raise RuntimeError(f"only {pool.size} L{swarm} particles at offset {low}-{high}")
            chosen.extend(rng.choice(pool, size=per_bin, replace=False).tolist()) # same number from every offset band
    ids = rn.keep_only(sim, ids, chosen)
    sim.t = 0.0 # the prerun doesn't count
    return sim, ids, labels


def finish_swarm_run(sim, ids, labels, cfg): # integrate to t_end, then classify who's left
    ids_start = ids.copy()
    ids = rn.integrate_and_prune(sim, ids, cfg.t_end)
    result = rn.measure_tadpoles(sim, ids)
    result["ids_start"] = ids_start
    result["start_swarm"] = labels[ids_start] # which swarm each one started in
    return result


def execute(cfg): # runs one config, saves the arrays (.npz) and the settings + counts (.json)
    runner = globals()["run_" + cfg.scenario] # "jump" finds run_jump
    result = runner(cfg)
    n4 = int(np.count_nonzero(result["swarm"] == 4))
    n5 = int(np.count_nonzero(result["swarm"] == 5))
    outdir = Path(cfg.outdir).expanduser() # ~ becomes the home folder
    outdir.mkdir(parents=True, exist_ok=True)
    stem = f"{cfg.scenario}_{cfg.label}_seed{cfg.seed}"
    np.savez(outdir / f"{stem}.npz", **result) # every array in the dict goes in one file
    with open(outdir / f"{stem}.json", "w") as handle:
        json.dump({**asdict(cfg), "N4": n4, "N5": n5}, handle, indent=2)
    return n4, n5


def run_control(cfg): # jupiter on its real orbit and nothing else, N4/N5 has to stay near 1
    sim, ids, labels = start_swarms(cfg, cfg.e_jupiter, 1.3)
    return finish_swarm_run(sim, ids, labels, cfg)


def attach_jump(sim, a_start, delta_a, tau, planet_index=1): # a(t) = a_start + delta_a (1 - exp(-t/tau)) with reboundx
    extras = reboundx.Extras(sim)
    migration = extras.load_force("exponential_migration")
    extras.add_force(migration)
    planet = sim.particles[planet_index]
    planet.params["em_tau_a"] = tau # the parameters live on the planet
    planet.params["em_aini"] = a_start
    planet.params["em_afin"] = a_start + delta_a
    return extras, migration # both are needed to switch it off later


def run_jump(cfg): # jupiter jumps delta_a outward (li et al 2023a)
    sim, ids, labels = start_swarms(cfg, cfg.e_jupiter, 1.3)
    extras, migration = attach_jump(sim, 5.2, cfg.delta_a, cfg.tau)
    ids = rn.integrate_and_prune(sim, ids, 15.0 * cfg.tau) # exp(-15) ~ 3e-7, the jump is over
    extras.remove_force(migration) # the rest runs faster without it
    return finish_swarm_run(sim, ids, labels, cfg)


def seed_swarms(cfg, e_jup, inc_jup_deg, factor=12): # the seeding step of start_swarms on its own, nothing integrated yet
    rng = np.random.default_rng(cfg.seed) # same seed, same draws as start_swarms
    sim = sun_jupiter(e_jup=e_jup, inc_jup_deg=inc_jup_deg)
    labels, offsets = seeding.add_trojan_swarms(
        sim,
        factor * cfg.n_per_swarm,
        5.2,
        (cfg.offset_min, cfg.offset_max),
        (0.0, 0.3),
        (cfg.inc_min, cfg.inc_max),
        rng,
    )
    sim.move_to_com()
    return sim, labels, offsets


def start_swarms_seeded(cfg, e_jup, inc_jup_deg): # the trojans start_swarms picks, put back where they were seeded
    _, chosen, labels = start_swarms(cfg, e_jup, inc_jup_deg) # the prerun only decides who gets picked
    sim, _, offsets = seed_swarms(cfg, e_jup, inc_jup_deg) # a fresh copy of the seeded state, t = 0
    ids = rn.keep_only(sim, np.arange(labels.size), chosen)
    return sim, ids, labels, offsets


def run_jump_restart(cfg): # the jump with every trojan starting from its seeded point, like li et al (probably)
    sim, ids, labels, offsets = start_swarms_seeded(cfg, cfg.e_jupiter, 1.3)
    ids_jump = ids.copy() # everyone who starts the jump
    extras, migration = attach_jump(sim, 5.2, cfg.delta_a, cfg.tau)
    ids = rn.integrate_and_prune(sim, ids, 15.0 * cfg.tau)
    extras.remove_force(migration)
    result = finish_swarm_run(sim, ids, labels, cfg)
    result["ids_after_jump"] = result["ids_start"] # finish_swarm_run only sees who is left at 15 tau
    result["after_jump_swarm"] = result["start_swarm"]
    result["ids_start"] = ids_jump
    result["start_swarm"] = labels[ids_jump]
    result["start_offset"] = offsets[ids_jump] # deg past L4/L5 at the start
    return result







def passing_planet_state(sim, mass, d_over_a, theta_deg, a_star=5.2, inc_deg=0.0): # parabolic planet aimed at L5 (li et al 2023b)
    mu = sim.G * (sim.particles[0].m + mass)
    # parabola frame: axis along x, sun at the focus, planet starts far away
    x0 = -40.0 * a_star
    y0 = -d_over_a * a_star
    p = np.hypot(x0, y0) + x0 # semi-latus rectum from r = p / (1 + cos f), perihelion = p/2
    f0 = np.arctan2(y0, x0) # true anomaly
    vx0 = -np.sqrt(mu / p) * np.sin(f0)
    vy0 = np.sqrt(mu / p) * (1.0 + np.cos(f0))
    # tilt about the x axis
    inc = np.radians(inc_deg)
    y1, z1 = y0 * np.cos(inc), y0 * np.sin(inc)
    vy1, vz1 = vy0 * np.cos(inc), vy0 * np.sin(inc)
    # rotate so theta is measured from jupiter, then shift to the sun
    star, planet = sim.particles[0], sim.particles[1]
    rot = np.arctan2(planet.y - star.y, planet.x - star.x) - np.radians(theta_deg)
    c, s = np.cos(rot), np.sin(rot)
    return dict(
        m=mass,
        x=star.x + c * x0 - s * y1,
        y=star.y + s * x0 + c * y1,
        z=star.z + z1,
        vx=star.vx + c * vx0 - s * vy1,
        vy=star.vy + s * vx0 + c * vy1,
        vz=star.vz + vz1,
    ) # sim.add(**state) adds it


def rebuilt_simulation(sim, massive, tests, integrator, dt): # fresh sim from particle copies, switching integrators mid-run crashed
    fresh = rebound.Simulation()
    fresh.units = ("yr", "AU", "Msun")
    for particle in massive:
        fresh.add(particle)
    fresh.N_active = fresh.N
    fresh.testparticle_type = 0
    for particle in tests:
        fresh.add(particle)
    fresh.integrator = integrator
    fresh.dt = dt
    fresh.move_to_com()
    return fresh


def fly_planet_past(sim, cfg, duration=300.0, sample_dt=0.02): # 300 yr of ias15 with the extra planet, then back to mercurius without it
    massive = [sim.particles[i].copy() for i in range(sim.N_active)]
    tests = [sim.particles[i].copy() for i in range(sim.N_active, sim.N)]
    state = passing_planet_state(sim, cfg.planet_mass * M_JUPITER, cfg.planet_d, cfg.planet_theta, inc_deg=cfg.planet_inc)
    flyby = rebuilt_simulation(sim, massive + [rebound.Particle(simulation=sim, **state)], tests, "ias15", sample_dt / 2.0)
    positions = np.empty((flyby.N, 3)) # filled in place every sample
    closest = np.full(flyby.N - flyby.N_active, np.inf) # each particle's closest approach to the planet, AU
    previous = None
    for t in np.arange(sample_dt, duration + sample_dt / 2.0, sample_dt):
        flyby.integrate(t)
        flyby.serialize_particle_data(xyz=positions)
        relative = positions[flyby.N_active:] - positions[2] # test particles relative to the planet (index 2)
        if previous is not None:
            # straight line between samples, closest point on that line
            step = relative - previous
            fraction = np.clip(-np.sum(previous * step, axis=1) / np.sum(step * step, axis=1), 0.0, 1.0)
            nearest = previous + fraction[:, np.newaxis] * step
            closest = np.minimum(closest, np.linalg.norm(nearest, axis=1))
        previous = relative
    massive = [flyby.particles[i].copy() for i in range(2)] # sun and jupiter, the planet is gone
    tests = [flyby.particles[i].copy() for i in range(flyby.N_active, flyby.N)]
    after = rebuilt_simulation(flyby, massive, tests, "mercurius", 0.5)
    return after, closest


def run_passing(cfg): # a planet passes once through L5 (li et al 2023b)
    sim, ids, labels = start_swarms(cfg, 0.0, 0.0) # circular, flat jupiter like the paper
    sim, closest = fly_planet_past(sim, cfg)
    result = finish_swarm_run(sim, ids, labels, cfg)
    result["closest"] = closest # used for binary survival
    return result











def pirani_track(fraction, track): # (a in AU, mass in Msun) a fraction 0 to 1 of the way through growth, read off pirani et al 2019 fig 1
    a_points = np.array([18.0, 18.0, 17.5, 16.7, 15.2, 13.7, 12.0, 9.5, 7.8, 6.2, 5.4])
    m_points = np.array([0.01, 0.3, 1.0, 3.0, 10.0, 20.0, 30.0, 50.0, 100.0, 250.0, 318.0]) # earth masses
    s_points = np.array([0.0, 0.20, 0.32, 0.42, 0.52, 0.60, 0.68, 0.78, 0.86, 0.94, 1.0])
    mass = np.exp(np.interp(fraction, s_points, np.log(m_points))) * M_EARTH # interp the log, mass spans 4 decades
    inward = np.interp(fraction, s_points, a_points)
    if track == "inward":
        return inward, mass
    if track == "insitu":
        return 5.4, mass
    if track == "outward":
        return 23.4 - inward, mass # mirror of inward, 5.4 out to 18 AU
    raise ValueError(f"unknown track {track}") # better than running the wrong thing overnight


def add_disk_rings(sim, inner, outer, n_per_ring, rng): # cold planetesimals in 0.5 AU rings from inner to outer
    for ring_start in np.arange(inner, outer - 0.25, 0.5):
        for _ in range(n_per_ring):
            sim.add(
                a=rng.uniform(ring_start, ring_start + 0.5),
                e=rng.uniform(0.0, 0.01),
                inc=np.radians(rng.uniform(0.0, 0.01)),
                Omega=rng.uniform(0.0, 2.0 * np.pi),
                omega=rng.uniform(0.0, 2.0 * np.pi),
                f=rng.uniform(0.0, 2.0 * np.pi),
            )


def run_growth(cfg): # a small core grows into jupiter while it migrates, trojans get captured out of the disk (pirani et al 2019)
    rng = np.random.default_rng(cfg.seed)
    duration = 0.69e6 # yr of growth
    step = 50.0 # yr between steering updates
    a0, m0 = pirani_track(0.0, cfg.track)
    sim = sun_jupiter(e_jup=0.0, inc_jup_deg=0.0, mass=m0, a=a0)
    sim.integrator = "whfast"
    inner, outer = (16.5, 19.5) if cfg.track == "inward" else (4.4, 6.4) # disk around where the core starts
    add_disk_rings(sim, inner, outer, cfg.n_per_ring, rng)
    sim.move_to_com()
    ids = np.arange(sim.N - sim.N_active)

    extras = reboundx.Extras(sim)
    migration = extras.load_force("modify_orbits_forces") # da/dt = a / tau_a, negative tau_a moves it in
    extras.add_force(migration)
    growth = extras.load_operator("modify_mass") # m grows as exp(t / tau_mass)
    extras.add_operator(growth)

    # every 50 yr, set tau_a and tau_mass so jupiter lands on the track 50 yr later
    for k, t in enumerate(np.arange(0.0, duration, step)):
        target_a, target_m = pirani_track(min((t + step) / duration, 1.0), cfg.track)
        jupiter = sim.particles[1]
        a_now = jupiter.orbit(primary=sim.particles[0]).a
        rate = (target_a - a_now) / step
        jupiter.params["tau_a"] = a_now / rate if abs(rate) > 1e-12 else 1e15 # 1e15 yr is basically off
        grows = target_m > jupiter.m * (1.0 + 1e-14)
        jupiter.params["tau_mass"] = step / np.log(target_m / jupiter.m) if grows else 1e15
        sim.integrate(t + step, exact_finish_time=0)
        if k % 40 == 0: # prune every 2000 yr
            ids = rn.remove_lost(sim, ids, 1.0, 60.0)

    # growth is done: switch both off, keep particles near jupiter's a, then run t_end more years
    jupiter = sim.particles[1]
    jupiter.params["tau_a"] = 1e15
    jupiter.params["tau_mass"] = 1e15
    a_jupiter = jupiter.orbit(primary=sim.particles[0]).a
    near = []
    for k in range(len(ids)):
        orbit = sim.particles[sim.N_active + k].orbit(primary=sim.particles[0])
        if abs(orbit.a - a_jupiter) < 0.6: # AU
            near.append(int(ids[k]))
    ids = rn.keep_only(sim, ids, near)
    ids = rn.integrate_and_prune(sim, ids, duration + cfg.t_end, r_min=1.0, r_max=60.0)
    return rn.measure_tadpoles(sim, ids)