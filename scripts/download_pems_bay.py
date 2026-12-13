"""Downloads genuine PEMS-BAY Dataset A (325 sensors, 5-min intervals) from Zenodo 4264445."""

import os
import urllib.request

ZENODO_FILES = {
    "data/pems-bay.h5": "https://zenodo.org/records/4264445/files/pems-bay.h5?download=1",
    "data/adj_mx_bay.pkl": "https://zenodo.org/records/4264445/files/adj_mx_bay.pkl?download=1",
}


def download_pems_bay() -> None:
    os.makedirs("data", exist_ok=True)
    for dest, url in ZENODO_FILES.items():
        if os.path.exists(dest):
            print(f"[SKIP] {dest} already exists.")
            continue
        print(f"Downloading {url} -> {dest} ...")
        urllib.request.urlretrieve(url, dest)
        size_mb = os.path.getsize(dest) / (1024 * 1024)
        print(f"[OK] Saved {dest} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    download_pems_bay()
