from concurrent.futures import ProcessPoolExecutor

from astrotools.trojans.scenarios import RunConfig, execute


# Settings for this run
#SCENARIO = "jump" # control, jump, passing or growth
# label for the file names, seeds, then only the settings that differ from the RunConfig defaults in scenarios.py
#RUNS = [("test", [1], {"n_per_swarm": 500, "t_end": 20000, "outdir": "~/trojan_runs/tests"})]


#SCENARIO = "control"
#RUNS = [ ("test", [1], {"n_per_swarm": 20, "t_end": 5000, "outdir": "~/trojan_runs/tests"})]

#SCENARIO = "growth" 

""" RUNS = [
    ("inward", [1, 2], {"track": "inward", "t_end": 2e5}),
    ("insitu", [1], {"track": "insitu", "t_end": 2e5}),
    ("outward", [1], {"track": "outward", "t_end": 2e5}),
] """

""" RUNS = [
    ("I0-5", [1], {"n_per_swarm": 1000, "inc_min": 0.0, "inc_max": 5.0}),
    ("I5-10", [1], {"n_per_swarm": 1000, "inc_min": 5.0, "inc_max": 10.0}),
    ("I10-15", [1], {"n_per_swarm": 1000, "inc_min": 10.0, "inc_max": 15.0}),
    ("I15-20", [1], {"n_per_swarm": 1000, "inc_min": 15.0, "inc_max": 20.0}),
    ("I20-30", [1], {"n_per_swarm": 1000, "inc_min": 20.0, "inc_max": 30.0}),
    ("I30-40", [1], {"n_per_swarm": 1000, "inc_min": 30.0, "inc_max": 40.0}),
] """


'''
SETTINGS = {"n_per_swarm": 1000, "offset_min": 0.0, "offset_max": 40.0}
RUNS = [
    ("I0-5", [1], {**SETTINGS, "inc_min": 0.0, "inc_max": 5.0}),
    ("I5-10", [1], {**SETTINGS, "inc_min": 5.0, "inc_max": 10.0}),
    ("I10-15", [1], {**SETTINGS, "inc_min": 10.0, "inc_max": 15.0}),
    ("I15-20", [1], {**SETTINGS, "inc_min": 15.0, "inc_max": 20.0}),
    ("I20-30", [1], {**SETTINGS, "inc_min": 20.0, "inc_max": 30.0}),
    ("I30-40", [1], {**SETTINGS, "inc_min": 30.0, "inc_max": 40.0}),
]
'''

SCENARIO = "passing"

SETTINGS = {"n_per_swarm": 1000, "offset_min": 0.0, "offset_max": 40.0}
RUNS = [
    ("m15I0-5", [1], {**SETTINGS, "planet_mass": 1.5, "inc_min": 0.0, "inc_max": 5.0}),
    ("m15I5-10", [1], {**SETTINGS, "planet_mass": 1.5, "inc_min": 5.0, "inc_max": 10.0}),
    ("m15I10-15", [1], {**SETTINGS, "planet_mass": 1.5, "inc_min": 10.0, "inc_max": 15.0}),
    ("m15I15-20", [1], {**SETTINGS, "planet_mass": 1.5, "inc_min": 15.0, "inc_max": 20.0}),
    ("m15I20-30", [1], {**SETTINGS, "planet_mass": 1.5, "inc_min": 20.0, "inc_max": 30.0}),
    ("m3I0-5", [1], {**SETTINGS, "planet_mass": 3.0, "inc_min": 0.0, "inc_max": 5.0}),
    ("m3I5-10", [1], {**SETTINGS, "planet_mass": 3.0, "inc_min": 5.0, "inc_max": 10.0}),
    ("m3I10-15", [1], {**SETTINGS, "planet_mass": 3.0, "inc_min": 10.0, "inc_max": 15.0}),
    ("m3I15-20", [1], {**SETTINGS, "planet_mass": 3.0, "inc_min": 15.0, "inc_max": 20.0}),
    ("m3I20-30", [1], {**SETTINGS, "planet_mass": 3.0, "inc_min": 20.0, "inc_max": 30.0}),
]



def main():
    configs = []
    for label, seeds, settings in RUNS:
        for seed in seeds:
            configs.append(RunConfig(SCENARIO, seed=seed, label=label, **settings))
    print("Running", SCENARIO, "x", len(configs), flush=True)
    with ProcessPoolExecutor() as pool: # every run on its own core, all at once
        futures = [pool.submit(execute, config) for config in configs]
        for config, future in zip(configs, futures):
            n4, n5 = future.result() # waits for this run to finish
            ratio = n4 / n5 if n5 else float("inf")
            print(f"{config.label} seed {config.seed}: N4 = {n4}, N5 = {n5}, N4/N5 = {ratio:.3f}", flush=True)


if __name__ == "__main__":
    main()