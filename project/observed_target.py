from scipy import stats

from astrotools.trojans import catalog, compare, plotting

H_LIMIT = 13.8 # the census is about complete brighter than this


def main():
    table = catalog.build_observed_table("data/trojans")
    table.to_csv("data/trojans/observed.csv", index=False) # analyze_runs.py and size_check.py read this file
    print("Family members found:", (table["family"] != "").sum(), "of", len(table))
    print(table.loc[table["family"] != "", "family"].value_counts())

    complete = table[table["H"] < H_LIMIT]
    background = complete[complete["family"] == ""] # families removed
    n4_all, n5_all = (complete["swarm"] == 4).sum(), (complete["swarm"] == 5).sum()
    n4, n5 = (background["swarm"] == 4).sum(), (background["swarm"] == 5).sum()
    print(f"\nH < {H_LIMIT}: with families N4/N5 = {n4_all}/{n5_all} = {n4_all / n5_all:.3f}")
    print(f"H < {H_LIMIT}: background   N4/N5 = {n4}/{n5} = {n4 / n5:.3f}")

    l4 = background[background["swarm"] == 4]
    l5 = background[background["swarm"] == 5]
    print(f"\nMedian proper inclination: L4 {l4['I_p'].median():.1f} deg, L5 {l5['I_p'].median():.1f} deg")
    print(f"Median libration amplitude: L4 {l4['D'].median():.1f} deg, L5 {l5['D'].median():.1f} deg")
    # KS test: could L4 and L5 come from the same distribution? small p means no
    for column in ["sinI_p", "e_p", "D"]:
        result = stats.ks_2samp(l4[column].dropna(), l5[column].dropna()) # a few objects have no D
        print(f"KS test on {column:7s}: D = {result.statistic:.3f}, p = {result.pvalue:.2g}")

    print("\nInclination bin   N4   N5   N4/N5")
    rows = compare.ratio_by_bin(background["I_p"], background["swarm"], compare.INCLINATION_BINS)
    for low, high, a, b, ratio, error in rows:
        print(f"{low:3d}-{high:<3d} deg     {a:4d} {b:4d}   {ratio:.2f} +/- {error:.2f}")

    title = f"The asymmetry lives at low inclination (H < {H_LIMIT}, no families)"
    plotting.plot_ratio_vs_inclination(rows, title, "figures/observed_ratio_vs_inclination.png")
    plotting.plot_inclination_histograms(l4["I_p"], l5["I_p"], "figures/observed_inclinations.png")
    plotting.show()


if __name__ == "__main__":
    main()