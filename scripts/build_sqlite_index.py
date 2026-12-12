"""
Offline helper: Build an indexed SQLite database from MPD CSV files
(playlists.csv, items.csv, tracks.csv, optional playlist_descr.csv)
so that 50-playlist lookup takes milliseconds.
"""

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_store import build_sqlite_from_csvs


def main() -> None:
    parser = argparse.ArgumentParser(description="Build SQLite index from MPD CSVs")
    parser.add_argument("--config", default=str(ROOT / "config.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    csv_folder = str((ROOT / cfg["paths"]["csv_folder"]).resolve())
    sqlite_path = str((ROOT / cfg["paths"]["sqlite_db_path"]).resolve())

    print(f"Building SQLite index from: {csv_folder}")
    print(f"Target DB: {sqlite_path}")
    build_sqlite_from_csvs(csv_folder, sqlite_path)
    print("SQLite index built successfully.")


if __name__ == "__main__":
    main()
