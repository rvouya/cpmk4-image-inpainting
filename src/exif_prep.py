"""Audit data personal di data/raw/: validasi EXIF utuh, pasangan frame NRP, dan syarat kondisi sulit."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd
from PIL import ExifTags, Image

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pass

from src.utils import SUPPORTED_IMAGE_EXTS


TAG_NAME_MAP = {v: k for k, v in ExifTags.TAGS.items()}
EXIF_IFD_TAG = 0x8769


def extract_exif_dict(path: Path) -> Dict[str, Any]:
    """Ekstrak metadata EXIF penting dari file foto asli (JPG/HEIC/PNG)."""
    info: Dict[str, Any] = {
        "filename": path.name,
        "width_raw": None,
        "height_raw": None,
        "make": "",
        "model": "",
        "datetime_original": "",
        "exposure_time": "",
        "f_number": "",
        "iso": "",
        "focal_length": "",
        "exif_intact": False,
    }
    try:
        with Image.open(path) as img:
            info["width_raw"], info["height_raw"] = img.size
            exif = img.getexif()
            flat: Dict[str, Any] = {}
            if exif:
                for tag_id, val in exif.items():
                    name = ExifTags.TAGS.get(tag_id, str(tag_id))
                    flat[name] = val
                try:
                    sub_ifd = exif.get_ifd(EXIF_IFD_TAG)
                    for tag_id, val in sub_ifd.items():
                        name = ExifTags.TAGS.get(tag_id, str(tag_id))
                        flat[name] = val
                except Exception:
                    pass

            info["make"] = str(flat.get("Make", "")).strip()
            info["model"] = str(flat.get("Model", "")).strip()
            info["datetime_original"] = str(
                flat.get("DateTimeOriginal", flat.get("DateTime", ""))
            ).strip()
            info["exposure_time"] = str(flat.get("ExposureTime", "")).strip()
            info["f_number"] = str(flat.get("FNumber", "")).strip()
            info["iso"] = str(flat.get("ISOSpeedRatings", flat.get("PhotographicSensitivity", ""))).strip()
            info["focal_length"] = str(flat.get("FocalLength", "")).strip()
            info["exif_intact"] = bool(info["make"] or info["model"] or info["datetime_original"])
    except Exception as exc:
        info["error"] = str(exc)

    return info


def discover_dataset(
    raw_dir: Path,
    manifest_path: Path | None = None,
) -> Tuple[List[Dict[str, Any]], pd.DataFrame]:
    """Temukan seluruh foto personal (dan pembanding ext_ jika ada), pasangan frame NRP, serta audit EXIF.

    Konvensi nama file di `data/raw/`:
    - Foto utama personal: `foto_01.jpg` (atau `.heic`/`.png`, tanpa akhiran `_nrp` dan tanpa awalan `ext_`)
    - Frame NRP pendamping: `foto_01_nrp.jpg` (stem sama + `_nrp`, atau berada di subfolder `nrp_frames/`)
    - Foto eksternal (opsional): berawalan `ext_` (dipisahkan dari statistik data personal)
    """
    raw_dir = Path(raw_dir)
    if not raw_dir.exists():
        return [], pd.DataFrame()

    all_files = sorted(
        p for p in raw_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS
    )

    nrp_lookup: Dict[str, Path] = {}
    main_files: List[Path] = []

    # Cek juga subfolder nrp_frames/ jika pengguna memisahkan frame NRP di sana
    nrp_subdir = raw_dir / "nrp_frames"
    if nrp_subdir.exists():
        for p in sorted(nrp_subdir.iterdir()):
            if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTS:
                key = p.stem.lower().removesuffix("_nrp").removesuffix("-nrp")
                nrp_lookup[key] = p

    for p in all_files:
        stem_low = p.stem.lower()
        if stem_low.endswith("_nrp") or stem_low.endswith("-nrp") or stem_low.startswith("nrp_"):
            key = stem_low.removesuffix("_nrp").removesuffix("-nrp").removeprefix("nrp_")
            nrp_lookup[key] = p
        else:
            main_files.append(p)

    # Muat manifest kondisi & posisi mask kustom (jika ada)
    manifest_map: Dict[str, Dict[str, Any]] = {}
    if manifest_path is not None and Path(manifest_path).exists():
        df_m = pd.read_csv(manifest_path)
        for _, row in df_m.iterrows():
            fname = str(row["filename"]).strip().lower()
            stem = Path(fname).stem
            manifest_map[fname] = row.to_dict()
            manifest_map[stem] = row.to_dict()

    records: List[Dict[str, Any]] = []
    exif_rows: List[Dict[str, Any]] = []

    for p in main_files:
        stem_low = p.stem.lower()
        is_external = stem_low.startswith("ext_")
        nrp_path = nrp_lookup.get(stem_low)

        exif = extract_exif_dict(p)
        meta = manifest_map.get(p.name.lower()) or manifest_map.get(stem_low) or {}

        category = str(meta.get("category", "umum")).strip() or "umum"
        if is_external:
            category = "eksternal"
        cx = float(meta["center_x"]) if "center_x" in meta and pd.notna(meta["center_x"]) else 0.5
        cy = float(meta["center_y"]) if "center_y" in meta and pd.notna(meta["center_y"]) else 0.5
        location = str(meta.get("location", "")).strip() if pd.notna(meta.get("location", "")) else ""
        notes = str(meta.get("notes", "")).strip() if pd.notna(meta.get("notes", "")) else ""

        rec = {
            "id": p.stem,
            "path": p,
            "nrp_path": nrp_path,
            "is_external": is_external,
            "category": category,
            "center_frac": (cx, cy),
            "location": location,
            "notes": notes,
            "exif": exif,
        }
        records.append(rec)

        exif_row = dict(exif)
        exif_row["is_external"] = is_external
        exif_row["category"] = category
        exif_row["has_nrp_frame"] = nrp_path is not None
        exif_row["nrp_frame_file"] = nrp_path.name if nrp_path is not None else ""
        exif_row["location"] = location
        exif_rows.append(exif_row)

    df_exif = pd.DataFrame(exif_rows)
    return records, df_exif
