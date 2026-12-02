import pandas as pd

from astrotools.trojans import compare

BROAD_BINS = [(0, 10), (10, 20), (20, 60)] # deg, wide so each group still has enough objects


def load_background(path="data/trojans/observed.csv"): # family-free table from day 11, all H
    table = pd.read_csv(path, dtype={"id": str}, keep_default_na=False, na_values=[""])
    table["family"] = table["family"].fillna("")
    return table[table["family"] == ""]


def print_size_table(background, h_ranges=((0.0, 12.0), (12.0, 13.8))): # big (H < 12) vs smaller trojans
    for h_low, h_high in h_ranges:
        group = background[(background["H"] >= h_low) & (background["H"] < h_high)]
        n4, n5 = (group["swarm"] == 4).sum(), (group["swarm"] == 5).sum()
        print(f"\n{h_low} <= H < {h_high}: N4/N5 = {n4}/{n5} = {n4 / n5:.2f}")
        for low, high, a, b, ratio, error in compare.ratio_by_bin(group["I_p"], group["swarm"], BROAD_BINS):
            print(f"  {low:2d}-{high:<2d} deg  {a:4d} {b:4d}  {ratio:.2f} +/- {error:.2f}")


if __name__ == "__main__":
    print_size_table(load_background())