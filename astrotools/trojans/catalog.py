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