#!/usr/bin/env python3
"""
Download every raw dataset this project uses, and rebuild the NHTS code
lookups from the official codebook.

The raw data is ~290 MB and is deliberately not committed to git. Run this
once after cloning:

    python scripts/download_data.py

Everything downloaded is public and free; no accounts, keys or logins.
"""

from __future__ import annotations

import io
import re
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

NHTS_2017_CSV = "https://nhts.ornl.gov/assets/2016/download/csv.zip"
NHTS_2022_CSV = "https://nhts.ornl.gov/assets/2022/download/csv.zip"
NHTS_CODEBOOK = "https://nhts.ornl.gov/assets/codebook_v1.2.pdf"
CARSCOM_PARQUET = (
    "https://huggingface.co/datasets/KTHESAT/usa-used-car-market-cars-com/"
    "resolve/main/usa_used_cars_carscom_1_6m.parquet"
)
OPINRANK_ZIP = "https://archive.ics.uci.edu/static/public/205/opinrank+review+dataset.zip"


def _get(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [skip] {dest.relative_to(ROOT)} already present")
        return dest
    print(f"  [get ] {url}")
    with urllib.request.urlopen(url, timeout=600) as r, open(dest, "wb") as f:
        shutil.copyfileobj(r, f)
    print(f"         -> {dest.relative_to(ROOT)} ({dest.stat().st_size/1e6:.1f} MB)")
    return dest


def nhts_2017() -> None:
    print("\n[1/5] NHTS 2017 (primary interaction dataset)")
    out = RAW / "nhts2017"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "vehpub.csv").exists():
        print("  [skip] already extracted")
    else:
        tmp = out / "_csv.zip"
        _get(NHTS_2017_CSV, tmp)
        with zipfile.ZipFile(tmp) as z:
            for name in ("vehpub.csv", "hhpub.csv", "Citation.docx"):
                if name in z.namelist():
                    z.extract(name, out)
        tmp.unlink()
        # trippub.csv / perpub.csv are not used and total ~700 MB
    _get(NHTS_CODEBOOK, out / "codebook_v1.2.pdf")


def nhts_2022() -> None:
    print("\n[2/5] NHTS 2022 (optional temporal comparison)")
    out = RAW / "nhts2022"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "vehv2pub.csv").exists():
        print("  [skip] already extracted")
        return
    tmp = out / "_csv.zip"
    _get(NHTS_2022_CSV, tmp)
    with zipfile.ZipFile(tmp) as z:
        for name in ("vehv2pub.csv", "hhv2pub.csv"):
            if name in z.namelist():
                z.extract(name, out)
    tmp.unlink()


def carscom() -> None:
    print("\n[3/5] cars.com catalogue (item enrichment, CC BY 4.0)")
    _get(CARSCOM_PARQUET, RAW / "carscom" / "usa_used_cars_carscom_1_6m.parquet")


def opinrank() -> None:
    print("\n[4/5] OpinRank Edmunds reviews (item text, CC BY 4.0)")
    out = RAW / "opinrank"
    if (out / "cars").exists():
        print("  [skip] already extracted")
        return
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "_opinrank.zip"
    _get(OPINRANK_ZIP, tmp)
    with zipfile.ZipFile(tmp) as z:
        inner = z.read("OpinRankDataset.zip")
        with open(out / "OpinRankDataset.pdf", "wb") as f:
            f.write(z.read("OpinRankDataset.pdf"))
    with zipfile.ZipFile(io.BytesIO(inner)) as z2:
        for n in z2.namelist():
            if n.startswith("cars/"):
                z2.extract(n, out)
    tmp.unlink()


def code_lookups() -> None:
    """
    Rebuild nhts_make_codes.csv / nhts_model_codes.csv from the codebook PDF.

    NHTS publishes MAKE and MODEL only as numeric codes; the value labels
    exist nowhere but this PDF, so the lookups are parsed rather than
    hand-typed.
    """
    print("\n[5/5] NHTS make/model code lookups (parsed from the codebook)")
    out = RAW / "nhts2017"
    mk_p, md_p = out / "nhts_make_codes.csv", out / "nhts_model_codes.csv"
    if mk_p.exists() and md_p.exists():
        print("  [skip] lookups already present")
        return
    try:
        from pypdf import PdfReader
    except ImportError:
        print("  !! pypdf not installed - run: pip install -r requirements.txt")
        sys.exit(1)

    import csv

    reader = PdfReader(str(out / "codebook_v1.2.pdf"))
    DECL = re.compile(r"^([A-Z][A-Z0-9_]{2,})\s+([CN])\s+(\d+)\b\s*(.*)$")
    CODE = re.compile(r"^(-?\d{1,5}|XX)=(.+?)\s+([\d,]+)\s+([\d,]+)$")

    cur, makes, models = None, {}, {}

    def take(code, label, freq):
        if code == "XX" or code.startswith("-"):
            return
        if cur == "MAKE" and len(code) <= 2:
            makes.setdefault(code.zfill(2), (label, freq))
        elif cur == "MODEL" and len(code) in (4, 5):
            models.setdefault(code, (label, freq))

    for pg in range(61, 80):
        for line in (reader.pages[pg - 1].extract_text() or "").split("\n"):
            line = line.strip()
            d = DECL.match(line)
            if d:
                cur = d.group(1)
                c = CODE.match(d.group(4).strip())
                if c:
                    take(c.group(1), c.group(2).strip(), c.group(3))
                continue
            c = CODE.match(line)
            if c and cur in ("MAKE", "MODEL"):
                take(c.group(1), c.group(2).strip(), c.group(3))

    with open(mk_p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["make_code", "make_name", "unweighted_freq"])
        for k in sorted(makes, key=int):
            w.writerow([k, makes[k][0], makes[k][1].replace(",", "")])
    with open(md_p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model_code", "make_code", "model_name", "unweighted_freq"])
        for k in sorted(models, key=int):
            w.writerow([k, k[:-3].zfill(2), models[k][0], models[k][1].replace(",", "")])

    print(f"  wrote {len(makes)} makes and {len(models)} models")


if __name__ == "__main__":
    print("Downloading raw data into", RAW)
    nhts_2017()
    nhts_2022()
    carscom()
    opinrank()
    code_lookups()
    print("\nDone. Next: run notebooks/01_data_understanding.ipynb")
