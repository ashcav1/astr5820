import pandas as pd
from astrotools.trojans import catalog

#lookup the lucy targets

table = catalog.label_swarm(pd.read_csv("data/trojans/jpl_trojans.csv"))
print(table[table["name"] == "Patroclus"].T)
print(table["i"].describe())
print(table.sort_values("H").head(10)[["full_name", "H", "diameter", "i"]])

lucy = table[table["name"].isin(["Eurybates", "Polymele", "Leucus", "Orus", "Patroclus"])]
print(lucy[["name", "sigma", "swarm"]])