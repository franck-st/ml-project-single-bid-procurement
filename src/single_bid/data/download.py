import shutil
import urllib.request
from pathlib import Path

# permanent link of decp.parquet
URL = "https://www.data.gouv.fr/api/1/datasets/r/11cea8e8-df3e-4ed1-932b-781e2635e432"
RAW = Path("data/raw/decp.parquet")


def download():
    if RAW.exists():
        print("already there:", RAW)
        return RAW
    RAW.parent.mkdir(parents=True, exist_ok=True)

    # download in a .part file, so a cut download is not taken for a good one
    tmp = RAW.with_suffix(".part")
    print("downloading (it's big, a few hundred MB)...")
    with urllib.request.urlopen(URL) as response, open(tmp, "wb") as f:
        shutil.copyfileobj(response, f)
    tmp.rename(RAW)
    return RAW


if __name__ == "__main__":
    download()
