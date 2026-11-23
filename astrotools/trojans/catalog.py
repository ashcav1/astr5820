import json
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

JPL_URL = "https://ssd-api.jpl.nasa.gov/sbdb_query.api"
JPL_FIELDS = "spkid,full_name,pdes,name,epoch,e,a,q,i,om,w,ma,H,diameter,albedo,rot_per,condition_code"


def fetch_jpl_table(path): # every jupiter trojan (class TJN) from the JPL SBDB, saved as csv
    query = urllib.parse.urlencode({"fields": JPL_FIELDS, "sb-class": "TJN"})
    with urllib.request.urlopen(f"{JPL_URL}?{query}", timeout=180) as response:
        reply = json.load(response) # dict: "fields" = column names, "data" = one list per object
    table = pd.DataFrame(reply["data"], columns=reply["fields"])
    # JPL sends everything as text, so make the number columns numbers (blanks become NaN)
    numeric = ["epoch", "e", "a", "q", "i", "om", "w", "ma", "H", "diameter", "albedo", "rot_per", "condition_code"]
    table[numeric] = table[numeric].apply(pd.to_numeric, errors="coerce")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return table


def label_swarm(table): # sigma = lam - lam_J at each object's epoch, + is L4 and - is L5
    centuries = (table["epoch"] - 2451545.0) / 36525.0 # julian centuries since J2000
    lam_jupiter = 34.33479152 + 3034.90371757 * centuries # jupiter's mean longitude, deg (JPL mean elements)
    lam = table["om"] + table["w"] + table["ma"] # mean longitude = node + arg of peri + mean anomaly
    table = table.copy() # don't change the table that was passed in
    table["sigma"] = (lam - lam_jupiter + 180.0) % 360.0 - 180.0 # wrap to [-180, 180)
    table["swarm"] = np.where(table["sigma"] > 0.0, 4, 5)
    return table

# ADD TO: astrotools/trojans/catalog.py
FAMILY_URL = "https://sirrah.troja.mff.cuni.cz/~mira/tmp/trojans"

# one membership list per family (Vokrouhlicky et al. 2024), the number at the end is the HCM cutoff in m/s
L4_FAMILIES = [
    "3548_Eurybates_family.list_040",
    "624_Hektor_family.list_040",
    "9799_Thronium_family.list_020",
    "20961_Arkesiaos_family.list_040",
    "2797_Teucer_family.list_060_WO_INTERLOPERS",
    "4489_Dracius_family.list_060",
    "24534_2001CX27_family.list_060",
    "38599_1999XC210_family.list_060",
    "432306_2009SQ357_family.list_040",
]
L5_FAMILIES = [
    "4709_Ennomos_LOWI_family.list_050",
    "1867_Deiphobus_family.list_060_WO_INTERLOPERS",
    "247341_2001UV209_family.list_055",
    "261781_2006BG132_family.list_060",
]


def download(url, path): # skips anything already downloaded
    path = Path(path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as response:
        path.write_bytes(response.read())
    return path


def fetch_family_files(folder): # proper elements, libration amplitudes and the 13 family lists
    folder = Path(folder)
    # on the author's site "greeks" is L4 and "trojans" is L5
    download(f"{FAMILY_URL}/greeks-hcm_20230405_GS/follow.proper.pro", folder / "L4_proper.pro")
    download(f"{FAMILY_URL}/trojans-hcm_20230405_GS/follow.proper.pro", folder / "L5_proper.pro")
    download(f"{FAMILY_URL}/greeks-hcm_20230405_GS/follow.proper.out_dfD", folder / "L4_libration.out")
    download(f"{FAMILY_URL}/trojans-hcm_20230405_GS/follow.proper.out_dfD", folder / "L5_libration.out")
    for name in L4_FAMILIES:
        download(f"{FAMILY_URL}/trojans_L4_families_2023Apr/{name}", folder / "families" / name)
    for name in L5_FAMILIES:
        download(f"{FAMILY_URL}/trojans_L5_families_2023Apr/{name}", folder / "families" / name)


def read_proper_elements(folder, swarm): # one row per trojan: H, a_p, e_p, sinI_p, mean libration amplitude D, I_p
    folder = Path(folder)
    columns = ["id", "H", "a_p", "e_p", "sinI_p", "x1", "x2", "x3", "x4", "flag"]
    # id stays text since some are designations like 2022_XG1
    table = pd.read_csv(
        folder / f"L{swarm}_proper.pro", sep=r"\s+", header=None, names=columns, dtype={"id": str}
    )
    table = table[["id", "H", "a_p", "e_p", "sinI_p"]].copy()
    table["row"] = np.arange(1, len(table) + 1) # line number in the .pro file, the libration file points to it
    names = ["row", "t1", "a", "e", "I", "w", "O", "z", "i2", "t2", "da", "phi", "D", "z5", "z6", "z7"]
    # several lines per trojan (one per time window), only need row and D
    librations = pd.read_csv(
        folder / f"L{swarm}_libration.out", sep=r"\s+", header=None, names=names, usecols=["row", "D"]
    )
    mean_d = librations.groupby("row", as_index=False)["D"].mean() # average D over the windows
    table = table.merge(mean_d, on="row", how="left").drop(columns="row")
    table["swarm"] = swarm
    table["I_p"] = np.degrees(np.arcsin(table["sinI_p"]))
    return table


def read_family_list(path): # set of member ids
    members = set()
    with open(path, errors="replace") as handle:
        for line in handle:
            if line.startswith("#") or not line.strip(): # comments and blank lines
                continue
            words = line.split()
            members.add(words[1] if words[0] == "?" else words[0]) # unnumbered ones are "? designation"
    return members


def build_observed_table(folder): # both swarms with proper elements, D, and a family name ("" = background)
    folder = Path(folder)
    table = pd.concat([read_proper_elements(folder, 4), read_proper_elements(folder, 5)], ignore_index=True)
    table["family"] = ""
    for swarm, names in ((4, L4_FAMILIES), (5, L5_FAMILIES)):
        for name in names:
            members = read_family_list(folder / "families" / name)
            match = table["id"].isin(members) & (table["swarm"] == swarm) # an L4 family can't have L5 members
            table.loc[match, "family"] = name.split("_family")[0] # e.g. 3548_Eurybates
    return table