import numpy as np
from pathlib import Path
from astrotools.trojans import tracks

run = Path("~/trojan_runs/jump_restart_ctrl_seed1.npz").expanduser()
table = tracks.trojan_table(run) # the first call redoes the prerun and saves the start, later calls are instant
print(len(table), "Trojans started the main run")
print(table.groupby(["start_swarm", "fate"]).size())
print(table.head(3).round(3).to_string())

lost_l5 = table[(table.start_swarm == 5) & (table.fate == "removed during the jump")].index
kept_l4 = table[(table.start_swarm == 4) & (table.fate == "survived")].sort_values("amplitude").index
print("first L5 Trojans lost during the jump:", lost_l5[:5].tolist())
print("L4 survivors, smallest amplitude first:", kept_l4[:5].tolist())



from astrotools.trojans import plotting

ids = [kept_l4[0], kept_l4[-1], lost_l5[0]] # the calmest L4 survivor, the one with the biggest swing, and an L5 Trojan the jump threw out
track = tracks.follow(run, ids, np.arange(5.0, 20001.0, 5.0)) # every 5 years for the first 20,000
tracks.save_track(track, "~/trojan_runs/tracks/jump_restart_ctrl_seed1_three.npz")
print("followed", track["ids"].tolist(), "removed at", track["removed_at"].tolist())
plotting.plot_track_elements(track, "Three Trojans through the restarted jump", "figures/track_elements_three.png")
close = tracks.follow(run, ids, np.arange(0.25, 400.0, 0.25)) # finer, so the paths look smooth
plotting.plot_tracks_rotating(close, "The same three, first 400 years", "figures/track_rotating_three.png")