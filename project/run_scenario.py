from concurrent.futures import ProcessPoolExecutor

from astrotools.trojans.scenarios import RunConfig, execute


# Settings for this run
SCENARIO = "control" # control, jump, passing or growth
# label for the file names, seeds, then only the settings that differ from the RunConfig defaults in scenarios.py
RUNS = [("base", [1, 2], {})]


#SCENARIO = "control"
#RUNS = [ ("test", [1], {"n_per_swarm": 20, "t_end": 5000, "outdir": "~/trojan_runs/tests"})]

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