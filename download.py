"""Download the public data for HIP 7743 into data/. About 220 MB; files already there are kept."""
import io
import os
import re
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

GAIA_ID = "4954335455582406528"  # the same number in Gaia DR3 and DR4
RVBANK_NAME = "GJ65.2"           # HIP 7743 in HARPS-RVBank
RVBANK_ZIP = (
    "https://raw.githubusercontent.com/3fon3fonov/HARPS_RVBank/"
    "09626a652ddc93df8771ce3d818ee04a292f7585/HARPS_RVBank_ver02.csv.zip"
)

# The 16 public HARPS spectra taken after the 2015 fibre change, 2016 to 2025.
SPECTRA = """
ADP.2016-08-25T01:02:17.085 ADP.2018-06-09T01:02:59.513 ADP.2019-06-22T01:17:15.255
ADP.2019-09-08T01:02:09.396 ADP.2020-11-07T01:10:03.107 ADP.2020-12-15T01:09:13.535
ADP.2020-12-29T01:07:06.899 ADP.2021-10-21T01:15:04.828 ADP.2021-10-22T01:04:11.772
ADP.2021-10-30T01:10:22.769 ADP.2022-10-21T01:02:17.461 ADP.2022-10-27T01:05:33.333
ADP.2024-09-03T01:03:23.261 ADP.2024-10-15T01:29:59.111 ADP.2025-09-09T01:00:57.644
ADP.2025-10-03T01:05:06.199
""".split()


def get(url, tries=4):
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as reply:
                return reply.read()
        except OSError:
            if attempt == tries - 1:
                raise


def save(path, content):
    with open(path + ".part", "wb") as f:
        f.write(content)
    os.replace(path + ".part", path)


def gaia():
    path = "data/gaia_epoch_astrometry.csv"
    if not os.path.exists(path):
        query = urllib.parse.urlencode({
            "RETRIEVAL_TYPE": "EPOCH_ASTROMETRY",
            "ID": f"Gaia DR4 {GAIA_ID}",
            "RELEASE": "Gaia DR4",
            "FORMAT": "csv",
            "DATA_STRUCTURE": "DATAMODEL_STANDARD",
        })
        content = get("https://gea.esac.esa.int/data-server/data?" + query)
        if not content.startswith(b"solution_id"):
            raise RuntimeError(f"Unexpected reply from the Gaia archive: {content[:200]!r}")
        save(path, content)


def rvbank():
    path = "data/rvbank_hip7743.csv"
    if not os.path.exists(path):
        archive = zipfile.ZipFile(io.BytesIO(get(RVBANK_ZIP)))
        name = next(n for n in archive.namelist()
                    if n.endswith(".csv") and not n.startswith("__MACOSX"))
        table = pd.read_csv(archive.open(name), low_memory=False)
        save(path, table[table.target == RVBANK_NAME].to_csv(index=False).encode())


def spectrum(product):
    """Get one reduced spectrum and the archive's tar of pipeline products for it."""
    path = f"data/spectra/{product.replace(':', '_')}"
    if not os.path.exists(path + ".fits"):
        save(path + ".fits", get("https://dataportal.eso.org/dataPortal/file/" + product))
    if not os.path.exists(path + ".tar"):
        links = get("https://archive.eso.org/datalink/links?ID=ivo://eso.org/ID?" + product)
        rows = re.findall(r"<TR>.*?</TR>", links.decode(), re.S)
        extras = next(row for row in rows if "#auxiliary" in row)
        tar_id = re.findall(r"ADP\.[0-9T:.\-]+", extras)[-1]
        save(path + ".tar", get("https://dataportal.eso.org/dataPortal/file/" + tar_id))


if __name__ == "__main__":
    os.makedirs("data/spectra", exist_ok=True)
    gaia()
    print("Gaia DR4 epoch astrometry: done")
    rvbank()
    print("HARPS-RVBank velocities: done")
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(spectrum, SPECTRA))
    print(f"{len(SPECTRA)} HARPS spectra: done")
