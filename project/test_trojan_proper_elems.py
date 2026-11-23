from astrotools.trojans import catalog

table = catalog.build_observed_table("data/trojans")
print("Proper elements:", len(table), "Trojans (L4 and L5 together)")
print("Family members found:", (table["family"] != "").sum(), "of", len(table))
print(table.loc[table["family"] != "", "family"].value_counts())