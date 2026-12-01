# FILE: astrotools/trojans/tracks.py
import json
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np
import pandas as pd
import rebound

from astrotools.trojans import diagnostics as dg
from astrotools.trojans import run as rn
from astrotools.trojans import scenarios as sc

START_FOLDER = Path("~/trojan_runs/starts").expanduser() # saved starting states, one .bin and one .npz per run
WITH_PRERUN = ("control", "jump", "jump_restart", "passing") # growth has no prerun, so it isn't covered
FLYBY_YEARS = 300.0 # how long fly_planet_past keeps the planet


def load_run(path): # (RunConfig, dict of arrays) for one run, from its .json or .npz path
    path = Path(path).expanduser()
    with open(path.with_suffix(".json")) as handle:
        info = json.load(handle)
    names = {field.name for field in fields(sc.RunConfig)}
    cfg = sc.RunConfig(**{key: value for key, value in info.items() if key in names}) # drops N4 and N5
    with np.load(path.with_suffix(".npz")) as saved:
        result = {key: saved[key] for key in saved.files}
    return cfg, result


def starting_simulation(cfg): # the simulation at the moment the main run starts, rebuilt from the settings
    if cfg.scenario not in WITH_PRERUN:
        raise ValueError(f"{cfg.scenario} runs have no prerun, so there's no starting state to rebuild")
    e_jup, inc_jup = (0.0, 0.0) if cfg.scenario == "passing" else (cfg.e_jupiter, 1.3) # same as each run_ function
    if cfg.scenario == "jump_restart":
        return sc.start_swarms_seeded(cfg, e_jup, inc_jup) # the seeded state
    sim, ids, labels = sc.start_swarms(cfg, e_jup, inc_jup) # right after the 2000-yr prerun
    _, _, offsets = sc.seed_swarms(cfg, e_jup, inc_jup) # same seed, so the offsets line up with the ids
    return sim, ids, labels, offsets


def cached_start(cfg): # starting_simulation, saved to a file the first time so later calls skip the prerun
    START_FOLDER.mkdir(parents=True, exist_ok=True)
    stem = f"{cfg.scenario}_{cfg.label}_seed{cfg.seed}"
    state_file, id_file = START_FOLDER / f"{stem}.bin", START_FOLDER / f"{stem}.npz"
    settings = json.dumps(asdict(cfg), sort_keys=True) # a run with the same name but other settings gets rebuilt
    if state_file.exists() and id_file.exists():
        with np.load(id_file) as saved:
            if str(saved["settings"]) == settings:
                return rebound.Simulation(str(state_file)), saved["ids"], saved["labels"], saved["offsets"]
        state_file.unlink() # stale, save_to_file would append to it
    sim, ids, labels, offsets = starting_simulation(cfg)
    sim.save_to_file(str(state_file)) # every position, velocity and integrator setting, exactly
    np.savez(id_file, ids=ids, labels=labels, offsets=offsets, settings=settings)
    return sim, ids, labels, offsets


def trojan_table(path): # one row per trojan that started the main run, indexed by id: where it started and what became of it
    cfg, result = load_run(path)
    sim, ids, labels, offsets = cached_start(cfg)
    lam_j, lam, a, e, inc = rn.sample_particles(sim) # heliocentric elements at the start
    table = pd.DataFrame(
        {
            "start_swarm": labels[ids],
            "start_offset": offsets[ids], # deg past L4/L5 at seeding
            "start_sigma": dg.resonant_angle(lam, lam_j), # deg, where it is when the main run starts
            "start_a": a,
            "start_e": e,
            "start_inc": np.degrees(inc), # deg, to the reference plane
        },
        index=pd.Index(ids, name="id"),
    )
    end = pd.DataFrame(
        {"end_swarm": result["swarm"], "amplitude": result["amplitude"], "end_a": result["a"], "end_e": result["e"], "end_inc": result["inc"]},
        index=pd.Index(result["ids"], name="id"),
    )
    table = table.join(end) # trojans that were removed get NaN here
    table["end_swarm"] = table["end_swarm"].fillna(-1).astype(int) # -1 = removed
    if "closest" in result: # passing runs, lines up with ids_start
        table["closest"] = pd.Series(result["closest"], index=result["ids_start"])
    fate = np.where(table["end_swarm"] == table["start_swarm"], "survived", "removed")
    fate = np.where(table["end_swarm"].isin([4, 5]) & (table["end_swarm"] != table["start_swarm"]), "switched", fate)
    fate = np.where(table["end_swarm"] == 0, "not a tadpole", fate)
    after_jump = {"jump": "ids_start", "jump_restart": "ids_after_jump"}.get(cfg.scenario) # who was left at 15 tau
    if after_jump is not None:
        lost_early = ~table.index.isin(result[after_jump])
        fate = np.where(lost_early, "removed during the jump", fate)
    table["fate"] = fate
    return table


def record(sim, track, j, column, alive): # fills row j of every array in track from the simulation as it is now
    star, jupiter = sim.particles[0], sim.particles[1]
    angle = np.arctan2(jupiter.y - star.y, jupiter.x - star.x) # turn the frame by this so jupiter sits on +x
    c, s = np.cos(angle), np.sin(angle)
    positions = np.empty((sim.N, 3))
    sim.serialize_particle_data(xyz=positions) # every particle's x, y, z in one call
    relative = positions - positions[0] # heliocentric
    x_rot = c * relative[:, 0] + s * relative[:, 1]
    y_rot = -s * relative[:, 0] + c * relative[:, 1]
    lam_j, lam, a, e, inc = rn.sample_particles(sim)
    followed = np.array([int(i) in column for i in alive], dtype=bool) # alive can hold others when everyone=True
    cols = [column[int(i)] for i in alive[followed]]
    rows = np.arange(sim.N_active, sim.N)[followed]
    track["x"][j, cols] = x_rot[rows]
    track["y"][j, cols] = y_rot[rows]
    track["z"][j, cols] = relative[rows, 2]
    track["sigma"][j, cols] = dg.resonant_angle(lam, lam_j)[followed]
    track["a"][j, cols], track["e"][j, cols], track["inc"][j, cols] = a[followed], e[followed], np.degrees(inc[followed])
    track["jupiter_x"][j] = x_rot[1]
    track["jupiter_a"][j] = jupiter.orbit(primary=star).a
    if sim.N_active == 3: # the passing planet is index 2 during the flyby
        track["planet_x"][j], track["planet_y"][j] = x_rot[2], y_rot[2]


def removal_checks(cfg): # the times (on the main run's clock) where the run removes trojans outside 2-30 AU
    if cfg.scenario not in ("jump", "jump_restart"):
        return list(np.arange(1000.0, cfg.t_end, 1000.0)) + [cfg.t_end] # every 1000 yr, then t_end
    jump_end = 15.0 * cfg.tau
    checks = list(np.arange(1000.0, jump_end, 1000.0)) + [jump_end] # integrate_and_prune up to 15 tau
    if cfg.t_end > jump_end:
        checks += list(np.arange(jump_end + 1000.0, cfg.t_end, 1000.0)) + [cfg.t_end] # then on to t_end
    return checks


def prune(sim, alive, track, column, when): # the run's 2-30 AU check, noting when a followed trojan goes
    kept = rn.remove_lost(sim, alive)
    for gone in np.setdiff1d(alive, kept):
        if int(gone) in column:
            track["removed_at"][column[int(gone)]] = when
    return kept


def follow(path, ids, times, everyone=False): # replays a run, recording these trojans at each time (yr since the main run started)
    cfg, _ = load_run(path)
    sim, start_ids, labels, _ = cached_start(cfg)
    ids = np.unique(np.asarray(ids, dtype=int)) # sorted, the order they sit in the simulation
    missing = np.setdiff1d(ids, start_ids)
    if missing.size:
        raise ValueError(f"these ids didn't start the main run: {missing.tolist()}")
    alive = start_ids if everyone else rn.keep_only(sim, start_ids, ids) # everyone=True keeps the others in too
    times = np.sort(np.asarray(times, dtype=float))
    column = {int(i): k for k, i in enumerate(ids)}
    track = {name: np.full((times.size, ids.size), np.nan) for name in ("x", "y", "z", "sigma", "a", "e", "inc")}
    for name in ("jupiter_x", "jupiter_a", "planet_x", "planet_y"):
        track[name] = np.full(times.size, np.nan)
    track.update(t=times, ids=ids, start_swarm=labels[ids], removed_at=np.full(ids.size, np.nan))

    extras = migration = None
    if cfg.scenario in ("jump", "jump_restart"):
        extras, migration = sc.attach_jump(sim, 5.2, cfg.delta_a, cfg.tau)
    checks = removal_checks(cfg)
    clock = 0.0 # sim.t + clock = time since the main run started, since a flyby run restarts its clock
    flyby_grid = []
    if cfg.scenario == "passing": # same steps as fly_planet_past
        massive = [sim.particles[i].copy() for i in range(sim.N_active)]
        tests = [sim.particles[i].copy() for i in range(sim.N_active, sim.N)]
        state = sc.passing_planet_state(sim, cfg.planet_mass * sc.M_JUPITER, cfg.planet_d, cfg.planet_theta, inc_deg=cfg.planet_inc)
        sim = sc.rebuilt_simulation(sim, massive + [rebound.Particle(simulation=sim, **state)], tests, "ias15", 0.01)
        flyby_grid = list(np.arange(0.02, FLYBY_YEARS + 0.01, 0.02)) # the times fly_planet_past stops at

    for j, t in enumerate(times):
        if flyby_grid:
            while flyby_grid and flyby_grid[0] <= t + 1e-6: # ias15 lands on the same 0.02 yr steps as the run
                sim.integrate(flyby_grid.pop(0))
            if flyby_grid: # still in the flyby, nobody gets removed
                record(sim, track, j, column, alive)
                continue
            massive = [sim.particles[i].copy() for i in range(2)] # flyby over: drop the planet
            tests = [sim.particles[i].copy() for i in range(sim.N_active, sim.N)]
            sim = sc.rebuilt_simulation(sim, massive, tests, "mercurius", 0.5)
            clock = FLYBY_YEARS
        target = t - clock
        while checks and checks[0] <= target: # the removals and switch-offs the run did before this time
            sim.integrate(checks[0], exact_finish_time=0)
            alive = prune(sim, alive, track, column, checks[0] + clock)
            if migration is not None and checks[0] >= 15.0 * cfg.tau: # run_jump turns the jump off here
                extras.remove_force(migration)
                migration = None
            checks.pop(0)
        if sim.N == sim.N_active:
            break # everyone has been removed
        if target > sim.t:
            sim.integrate(target, exact_finish_time=0)
        record(sim, track, j, column, alive)
    return track


def save_track(track, filename): # keeps a followed track so plots and animations don't need the integration again
    path = Path(filename).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **track)


def load_track(filename):
    with np.load(Path(filename).expanduser()) as saved:
        return {key: saved[key] for key in saved.files}