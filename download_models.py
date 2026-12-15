"""Skrip unduh bobot pretrained Big-LaMa (TorchScript) untuk reproducibility.

Bobot model TIDAK di-commit ke Git (di-ignore melalui .gitignore).
Jalankan: python download_models.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import requests
from tqdm import tqdm


LAMA_URLS = [
    "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt",
    "https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt",
]

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "big-lama.pt"


def download_lama_weights(dest: Path = DEFAULT_MODEL_PATH, force: bool = False) -> Path:
    """Unduh bobot TorchScript big-lama.pt (~200 MB) jika belum tersedia secara lokal."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and dest.stat().st_size > 100_000_000 and not force:
        print(f"[OK] Bobot LaMa sudah tersedia: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest

    last_err: Exception | None = None
    for url in LAMA_URLS:
        try:
            print(f"[INFO] Mengunduh big-lama.pt dari: {url}")
            tmp_path = dest.with_suffix(".pt.part")
            with requests.get(url, stream=True, timeout=60) as resp:
                resp.raise_for_status()
                total = int(resp.headers.get("content-length", 0))
                with open(tmp_path, "wb") as f, tqdm(
                    total=total,
                    unit="B",
                    unit_scale=True,
                    desc="big-lama.pt",
                ) as pbar:
                    for chunk in resp.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))
            tmp_path.replace(dest)
            print(f"[OK] Berhasil mengunduh ke: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
            return dest
        except Exception as exc:
            last_err = exc
            print(f"[WARN] Gagal mengunduh dari {url}: {exc}")

    raise RuntimeError(f"Gagal mengunduh bobot big-lama.pt dari semua mirror. Error terakhir: {last_err}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Unduh bobot pretrained Big-LaMa (big-lama.pt).")
    parser.add_argument("--dest", type=Path, default=DEFAULT_MODEL_PATH, help="Lokasi simpan big-lama.pt")
    parser.add_argument("--force", action="store_true", help="Unduh ulang meskipun file sudah ada")
    args = parser.parse_args()
    download_lama_weights(dest=args.dest, force=args.force)


if __name__ == "__main__":
    main()
