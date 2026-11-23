import pandas as pd

from astrotools.trojans import catalog

H_LIMITS = [12.0, 13.0, 13.8, 15.0, 99.0] # 13.8 is about where the census is complete, 99 keeps everything

table = pd.read_csv("data/trojans/jpl_trojans.csv")
print(table.head(3).T) # first 3 objects, transposed so each column is a row
print()
print("Missing values in each column:")
print(table.isna().sum())

table = catalog.label_swarm(table)
print()
far = (table["sigma"].abs() < 30) | (table["sigma"].abs() > 120) # nowhere near +-60
print("Objects far from +60 or -60 degrees:", far.sum())
for limit in H_LIMITS:
    bright = table[table["H"] < limit]
    n4 = (bright["swarm"] == 4).sum() # sum of a True/False column counts the Trues
    n5 = (bright["swarm"] == 5).sum()
    print(f"H < {limit:5.1f}:  L4 = {n4:6d}  L5 = {n5:6d}  N4/N5 = {n4 / n5:.3f}")