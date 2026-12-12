"""
Download Spotify Million Playlist Dataset from Kaggle (himanshuwagh/spotify-million)
using kagglehub and index it directly into SQLite (mpd_index.sqlite) for instant
50-playlist lookup without duplicating huge intermediate CSV files.
"""

import argparse
import json
import os
import sqlite3
import sys
from pathlib import Path

import kagglehub
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Download & index Kaggle MPD dataset into SQLite")
    parser.add_argument("--config", default=str(ROOT / "config.yaml"))
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    dataset_slug = cfg["paths"].get("kaggle_dataset", "himanshuwagh/spotify-million")
    sqlite_path = Path(cfg["paths"]["sqlite_db_path"])
    if not sqlite_path.is_absolute():
        sqlite_path = (ROOT / sqlite_path).resolve()

    print(f"Downloading/locating Kaggle dataset: {dataset_slug} ...")
    kaggle_path = Path(kagglehub.dataset_download(dataset_slug))
    print(f"Path to dataset files: {kaggle_path}")

    json_files = sorted(kaggle_path.rglob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No .json slice files found under {kaggle_path}")
    print(f"Found {len(json_files)} JSON slice files. Building SQLite index at {sqlite_path} ...")

    sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    if sqlite_path.exists():
        os.remove(sqlite_path)

    conn = sqlite3.connect(str(sqlite_path))
    cur = conn.cursor()
    cur.execute("PRAGMA journal_mode = WAL;")
    cur.execute("PRAGMA synchronous = NORMAL;")

    cur.execute("CREATE TABLE playlists (pid TEXT PRIMARY KEY, name TEXT, description TEXT)")
    cur.execute(
        "CREATE TABLE tracks (track_uri TEXT PRIMARY KEY, track_name TEXT, artist_name TEXT, album_name TEXT, duration_ms INTEGER)"
    )
    cur.execute("CREATE TABLE items (pid TEXT, pos INTEGER, track_uri TEXT)")

    seen_tracks = set()
    pl_batch = []
    tr_batch = []
    it_batch = []

    for jf in tqdm(json_files, desc="Indexing MPD JSON slices"):
        with jf.open("r", encoding="utf-8") as f:
            data = json.load(f)

        for pl in data.get("playlists", []):
            pid = str(pl["pid"])
            pl_batch.append((pid, pl.get("name", ""), pl.get("description", "")))

            for tr in pl.get("tracks", []):
                uri = tr["track_uri"]
                it_batch.append((pid, int(tr.get("pos", 0)), uri))
                if uri not in seen_tracks:
                    seen_tracks.add(uri)
                    tr_batch.append(
                        (
                            uri,
                            tr.get("track_name", ""),
                            tr.get("artist_name", ""),
                            tr.get("album_name", ""),
                            int(tr.get("duration_ms", 0)),
                        )
                    )

        if len(pl_batch) >= 10000:
            cur.executemany("INSERT OR REPLACE INTO playlists VALUES (?, ?, ?)", pl_batch)
            pl_batch.clear()
        if len(tr_batch) >= 50000:
            cur.executemany("INSERT OR REPLACE INTO tracks VALUES (?, ?, ?, ?, ?)", tr_batch)
            tr_batch.clear()
        if len(it_batch) >= 100000:
            cur.executemany("INSERT INTO items VALUES (?, ?, ?)", it_batch)
            it_batch.clear()

    if pl_batch:
        cur.executemany("INSERT OR REPLACE INTO playlists VALUES (?, ?, ?)", pl_batch)
    if tr_batch:
        cur.executemany("INSERT OR REPLACE INTO tracks VALUES (?, ?, ?, ?, ?)", tr_batch)
    if it_batch:
        cur.executemany("INSERT INTO items VALUES (?, ?, ?)", it_batch)

    cur.execute("CREATE INDEX idx_items_pid ON items(pid);")
    conn.commit()
    conn.close()
    print(f"Done! Indexed {len(seen_tracks)} unique tracks into {sqlite_path}")


if __name__ == "__main__":
    main()
