import numpy as np

from astrotools.trojans import diagnostics as dg

INCLINATION_BINS = [(0, 5), (5, 10), (10, 15), (15, 20), (20, 30), (30, 60)] # deg


def ratio_by_bin(values, swarm, bins): # one (low, high, N4, N5, ratio, error) per bin
    values, swarm = np.asarray(values), np.asarray(swarm) # same code for pandas columns and arrays
    rows = []
    for low, high in bins:
        inside = (values >= low) & (values < high)
        n4 = int(np.count_nonzero(swarm[inside] == 4))
        n5 = int(np.count_nonzero(swarm[inside] == 5))
        ratio, error = dg.ratio_with_error(n4, n5)
        rows.append((low, high, n4, n5, ratio, error))
    return rows