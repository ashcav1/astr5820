from astrotools.trojans import catalog

# downloads every known jupiter trojan, rerun to get a new list if needed
table = catalog.fetch_jpl_table("data/trojans/jpl_trojans.csv")
print("JPL table:", table.shape[0], "rows and", table.shape[1], "columns")