"""
Data access layer for Spotify Million Playlist Dataset (MPD) CSVs and SQLite index.
Supports fast lookup of tracks and metadata ONLY for the Top-K retrieved playlists.
"""

from __future__ import annotations

import csv
import os
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional


class MPDDataStore:
    """Provides playlist and track metadata lookup from SQLite (fast) or CSV (fallback)."""

    def __init__(
        self,
        csv_folder: Optional[str] = None,
        sqlite_db_path: Optional[str] = None,
    ) -> None:
        self.csv_folder = Path(csv_folder) if csv_folder else None
        self.sqlite_db_path = Path(sqlite_db_path) if sqlite_db_path else None
        self._conn: Optional[sqlite3.Connection] = None

        # In-memory caches used only in CSV fallback mode
        self._csv_loaded = False
        self._playlists: Dict[str, dict] = {}
        self._tracks: Dict[str, dict] = {}
        self._items: Dict[str, List[str]] = {}

        if self.sqlite_db_path and self.sqlite_db_path.exists():
            self._conn = sqlite3.connect(str(self.sqlite_db_path), check_same_thread=False)
            self._conn.row_factory = sqlite3.Row

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def _ensure_csv_loaded(self) -> None:
        if self._csv_loaded:
            return
        if not self.csv_folder or not self.csv_folder.exists():
            raise FileNotFoundError(
                f"Neither SQLite DB ({self.sqlite_db_path}) nor CSV folder ({self.csv_folder}) found."
            )

        playlists_csv = self.csv_folder / "playlists.csv"
        tracks_csv = self.csv_folder / "tracks.csv"
        items_csv = self.csv_folder / "items.csv"
        descr_csv = self.csv_folder / "playlists_descr.csv"
        if not descr_csv.exists():
            descr_csv = self.csv_folder / "playlist_descr.csv"

        if playlists_csv.exists():
            with playlists_csv.open("r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    pid = str(row["pid"]).strip()
                    self._playlists[pid] = {
                        "pid": pid,
                        "name": row.get("name", row.get("title", "")),
                        "description": row.get("description", ""),
                    }

        if descr_csv.exists():
            with descr_csv.open("r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    pid = str(row["pid"]).strip()
                    if pid in self._playlists:
                        self._playlists[pid]["description"] = row.get("description", "")
                    else:
                        self._playlists[pid] = {
                            "pid": pid,
                            "name": "",
                            "description": row.get("description", ""),
                        }

        with tracks_csv.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                uri = row["track_uri"].strip()
                self._tracks[uri] = {
                    "track_uri": uri,
                    "track_name": row.get("track_name", ""),
                    "artist_name": row.get("artist_name", ""),
                    "album_name": row.get("album_name", ""),
                    "duration_ms": int(row["duration_ms"]) if row.get("duration_ms") else 0,
                }

        with items_csv.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                pid = str(row["pid"]).strip()
                uri = row["track_uri"].strip()
                self._items.setdefault(pid, []).append(uri)

        self._csv_loaded = True

    def get_playlist_metadata(self, pids: List[str]) -> Dict[str, dict]:
        """Return {pid: {pid, name, description}} for requested playlist IDs."""
        pids_str = [str(p).strip() for p in pids]
        if not pids_str:
            return {}

        if self._conn is not None:
            placeholders = ",".join("?" for _ in pids_str)
            query = f"SELECT pid, name, description FROM playlists WHERE pid IN ({placeholders})"
            rows = self._conn.execute(query, pids_str).fetchall()
            return {
                str(r["pid"]): {
                    "pid": str(r["pid"]),
                    "name": r["name"] or "",
                    "description": r["description"] or "",
                }
                for r in rows
            }

        self._ensure_csv_loaded()
        return {
            pid: self._playlists.get(pid, {"pid": pid, "name": "", "description": ""})
            for pid in pids_str
        }

    def get_tracks_for_playlists(self, pids: List[str]) -> Dict[str, List[dict]]:
        """Return {pid: [track_dict, ...]} ONLY for the given list of playlist IDs."""
        pids_str = [str(p).strip() for p in pids]
        if not pids_str:
            return {}

        if self._conn is not None:
            placeholders = ",".join("?" for _ in pids_str)
            query = f"""
                SELECT i.pid, t.track_uri, t.track_name, t.artist_name, t.album_name, t.duration_ms
                FROM items i
                JOIN tracks t ON i.track_uri = t.track_uri
                WHERE i.pid IN ({placeholders})
                ORDER BY i.pid, i.pos
            """
            result: Dict[str, List[dict]] = {pid: [] for pid in pids_str}
            for r in self._conn.execute(query, pids_str):
                result[str(r["pid"])].append(
                    {
                        "track_uri": r["track_uri"],
                        "track_name": r["track_name"] or "",
                        "artist_name": r["artist_name"] or "",
                        "album_name": r["album_name"] or "",
                        "duration_ms": int(r["duration_ms"] or 0),
                    }
                )
            return result

        self._ensure_csv_loaded()
        result = {}
        for pid in pids_str:
            uris = self._items.get(pid, [])
            result[pid] = [self._tracks[u] for u in uris if u in self._tracks]
        return result


def build_sqlite_from_csvs(csv_folder: str, sqlite_db_path: str) -> None:
    """Build an indexed SQLite database from MPD CSVs for instant 50-playlist lookup."""
    csv_dir = Path(csv_folder)
    db_path = Path(sqlite_db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        os.remove(db_path)

    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.execute("PRAGMA journal_mode = WAL;")
    cur.execute("PRAGMA synchronous = NORMAL;")

    cur.execute(
        """
        CREATE TABLE playlists (
            pid TEXT PRIMARY KEY,
            name TEXT,
            description TEXT
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE tracks (
            track_uri TEXT PRIMARY KEY,
            track_name TEXT,
            artist_name TEXT,
            album_name TEXT,
            duration_ms INTEGER
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE items (
            pid TEXT,
            pos INTEGER,
            track_uri TEXT
        )
        """
    )

    # Load playlists + optional playlist_descr.csv
    descr_map: Dict[str, str] = {}
    descr_csv = csv_dir / "playlists_descr.csv"
    if not descr_csv.exists():
        descr_csv = csv_dir / "playlist_descr.csv"
    if descr_csv.exists():
        with descr_csv.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                descr_map[str(row["pid"]).strip()] = row.get("description", "")

    playlists_csv = csv_dir / "playlists.csv"
    if playlists_csv.exists():
        with playlists_csv.open("r", encoding="utf-8") as f:
            batch = []
            for row in csv.DictReader(f):
                pid = str(row["pid"]).strip()
                name = row.get("name", row.get("title", ""))
                descr = row.get("description", "") or descr_map.get(pid, "")
                batch.append((pid, name, descr))
                if len(batch) >= 50000:
                    cur.executemany("INSERT OR REPLACE INTO playlists VALUES (?, ?, ?)", batch)
                    batch.clear()
            if batch:
                cur.executemany("INSERT OR REPLACE INTO playlists VALUES (?, ?, ?)", batch)

    tracks_csv = csv_dir / "tracks.csv"
    with tracks_csv.open("r", encoding="utf-8") as f:
        batch = []
        for row in csv.DictReader(f):
            batch.append(
                (
                    row["track_uri"].strip(),
                    row.get("track_name", ""),
                    row.get("artist_name", ""),
                    row.get("album_name", ""),
                    int(row["duration_ms"]) if row.get("duration_ms") else 0,
                )
            )
            if len(batch) >= 50000:
                cur.executemany("INSERT OR REPLACE INTO tracks VALUES (?, ?, ?, ?, ?)", batch)
                batch.clear()
        if batch:
            cur.executemany("INSERT OR REPLACE INTO tracks VALUES (?, ?, ?, ?, ?)", batch)

    items_csv = csv_dir / "items.csv"
    with items_csv.open("r", encoding="utf-8") as f:
        batch = []
        for row in csv.DictReader(f):
            batch.append(
                (
                    str(row["pid"]).strip(),
                    int(row.get("track_position") or row.get("pos") or 0),
                    row["track_uri"].strip(),
                )
            )
            if len(batch) >= 100000:
                cur.executemany("INSERT INTO items VALUES (?, ?, ?)", batch)
                batch.clear()
        if batch:
            cur.executemany("INSERT INTO items VALUES (?, ?, ?)", batch)

    cur.execute("CREATE INDEX idx_items_pid ON items(pid);")
    conn.commit()
    conn.close()
