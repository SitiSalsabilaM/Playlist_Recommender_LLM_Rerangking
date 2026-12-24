import json
import os
import secrets
import sys
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import urlencode

import requests
import spotipy
import yaml
from dotenv import load_dotenv
from flask import Flask, jsonify, redirect, render_template, request, session, url_for
from spotipy.exceptions import SpotifyException

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

load_dotenv(ROOT / ".env")

from src.data_store import MPDDataStore
from src.llama_reranker import LlamaPlaylistReranker
from src.retriever import FTCRetriever, build_candidates_and_voting

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-secret-key")

LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
PLAYLIST_LOG_FILE = LOG_DIR / "saved_playlists.log"

SPOTIFY_SCOPES = "playlist-modify-public playlist-modify-private"
SPOTIFY_TOKEN_URL = "https://accounts.spotify.com/api/token"
SPOTIFY_AUTH_URL = "https://accounts.spotify.com/authorize"
SPOTIFY_ME_PLAYLISTS_URL = "https://api.spotify.com/v1/me/playlists"
SPOTIFY_PLAYLIST_ITEMS_URL_TEMPLATE = "https://api.spotify.com/v1/playlists/{playlist_id}/items"

_ENGINE = None


def _resolve_path(path_str: str) -> str:
    p = Path(path_str)
    return str(p if p.is_absolute() else (ROOT / p).resolve())


def get_engine():
    global _ENGINE
    if _ENGINE is not None:
        return _ENGINE

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    paths = cfg["paths"]
    ret_cfg = cfg["retrieval"]
    llm_cfg = cfg["reranker"]

    print("Loading FT-C retriever & precomputed playlist embeddings...")
    retriever = FTCRetriever(
        model_dir=_resolve_path(paths["ftc_model_dir"]),
        embeddings_pkl=_resolve_path(paths["playlist_embeddings_pkl"]),
        base_model_name=paths.get("base_model_name", "sentence-transformers/all-MiniLM-L6-v2"),
    )
    data_store = MPDDataStore(
        csv_folder=_resolve_path(paths["csv_folder"]),
        sqlite_db_path=_resolve_path(paths["sqlite_db_path"]),
    )
    reranker = LlamaPlaylistReranker(
        model=llm_cfg["model"],
        temperature=llm_cfg.get("temperature", 0.2),
        max_retries=llm_cfg.get("max_retries", 2),
        base_url=llm_cfg.get("base_url"),
        api_key=llm_cfg.get("api_key"),
    )

    _ENGINE = (retriever, data_store, reranker, ret_cfg, llm_cfg)
    print("Recommender engine ready.\n")
    return _ENGINE


def log_saved_playlist(playlist_name, playlist_uri, playlist_id, track_uris, user_id=None):
    log_entry = {
        "timestamp": datetime.utcnow().isoformat(),
        "playlist_name": playlist_name,
        "playlist_uri": playlist_uri,
        "playlist_id": playlist_id,
        "user_id": user_id,
        "track_uris": track_uris,
        "track_count": len(track_uris),
    }
    try:
        with open(PLAYLIST_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry) + "\n")
    except Exception as exc:
        print(f"Error logging playlist: {exc}")


def get_spotify_client_credentials():
    client_id = os.getenv("SPOTIFY_CLIENT_ID", "").strip()
    client_secret = os.getenv("SPOTIFY_CLIENT_SECRET", "").strip()
    return client_id, client_secret


def get_spotify_redirect_uri():
    configured = os.getenv("SPOTIFY_REDIRECT_URI", "").strip()
    if configured:
        return configured
    return request.host_url.rstrip("/") + url_for("spotify_callback")


def request_spotify_token(payload):
    client_id, client_secret = get_spotify_client_credentials()
    if not client_id or not client_secret:
        return None, "Spotify credentials are not configured on the server"

    payload = {
        **payload,
        "client_id": client_id,
        "client_secret": client_secret,
    }
    try:
        resp = requests.post(SPOTIFY_TOKEN_URL, data=payload, timeout=15)
    except Exception as exc:
        return None, f"Spotify token request failed: {exc}"

    if not resp.ok:
        return None, f"Spotify token request failed: {resp.text}"

    token_info = resp.json()
    token_info["expires_at"] = int(time.time()) + int(token_info.get("expires_in", 3600))
    return token_info, None


def get_valid_spotify_access_token():
    token_info = session.get("spotify_token_info")
    if not token_info:
        return None

    if int(token_info.get("expires_at", 0)) > int(time.time()) + 60:
        return token_info.get("access_token")

    refresh_token = token_info.get("refresh_token")
    if not refresh_token:
        session.pop("spotify_token_info", None)
        return None

    refreshed, err = request_spotify_token(
        {"grant_type": "refresh_token", "refresh_token": refresh_token}
    )
    if err:
        session.pop("spotify_token_info", None)
        return None

    refreshed.setdefault("refresh_token", refresh_token)
    if "scope" not in refreshed and "scope" in token_info:
        refreshed["scope"] = token_info["scope"]

    session["spotify_token_info"] = refreshed
    return refreshed.get("access_token")


def create_playlist_via_me_endpoint(access_token, playlist_name, is_public, description=""):
    payload = {
        "name": playlist_name,
        "public": is_public,
        "description": description or "Generated by FT-C + Metadata-Aware LLM Reranking",
    }
    headers = {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json",
    }
    return requests.post(SPOTIFY_ME_PLAYLISTS_URL, headers=headers, json=payload, timeout=15)


def add_items_to_playlist_via_items_endpoint(access_token, playlist_id, track_uris):
    headers = {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json",
    }
    url = SPOTIFY_PLAYLIST_ITEMS_URL_TEMPLATE.format(playlist_id=playlist_id)
    return requests.post(url, headers=headers, json={"uris": track_uris}, timeout=15)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/recommend")
def recommend():
    name = request.args.get("playlist_name", "").strip()
    description = request.args.get("description", "").strip()
    if not name:
        return jsonify({"error": "playlist_name required"}), 400

    try:
        retriever, data_store, reranker, ret_cfg, llm_cfg = get_engine()
        similar_playlists = retriever.retrieve_similar_playlists(
            playlist_title=name,
            top_k=ret_cfg["top_k_playlists"],
        )
        voting_df, candidates_df, ret_stats = build_candidates_and_voting(
            similar_playlists=similar_playlists,
            data_store=data_store,
            top_n_voting=llm_cfg["top_n_recommendations"],
            max_candidates_for_llm=ret_cfg["max_candidates_for_llm"],
            return_stats=True,
        )

        mode = "llm_reranking"
        try:
            reranked_df, _ = reranker.rerank(
                title=name,
                candidates_df=candidates_df,
                user_context=description or "None provided",
                top_n=llm_cfg["top_n_recommendations"],
            )
            result_df = reranked_df
        except Exception as exc:
            print(f"LLM reranking fallback to voting: {exc}")
            mode = "voting_fallback"
            result_df = voting_df

        voting_top_keys = {
            (str(r.song).strip().lower(), str(r.artist).strip().lower())
            for r in voting_df.itertuples(index=False)
        }
        result_keys = [
            (str(r.song).strip().lower(), str(r.artist).strip().lower())
            for r in result_df.itertuples(index=False)
        ]
        overlap_count = sum(1 for k in result_keys if k in voting_top_keys)
        promoted_count = max(len(result_df) - overlap_count, 0)

        voting_mean_freq = float(voting_df["occurrences"].mean()) if not voting_df.empty else 0.0
        result_mean_freq = float(result_df["occurrences"].mean()) if not result_df.empty else 0.0
        voting_artist_div = (
            len({str(r.artist).strip().lower() for r in voting_df.itertuples(index=False)}) / len(voting_df)
            if not voting_df.empty
            else 0.0
        )
        result_artist_div = (
            len({str(r.artist).strip().lower() for r in result_df.itertuples(index=False)}) / len(result_df)
            if not result_df.empty
            else 0.0
        )

        sim_scores = [float(sim) for _, sim in similar_playlists]
        process_info = {
            "total_indexed_playlists": len(retriever.pids),
            "embedding_dim": int(retriever.norm_matrix.shape[1]),
            "retrieved_playlists_k": len(similar_playlists),
            "max_similarity": round(max(sim_scores), 4) if sim_scores else 0.0,
            "min_similarity": round(min(sim_scores), 4) if sim_scores else 0.0,
            "total_raw_tracks": ret_stats["total_raw_tracks"],
            "total_unique_tracks": ret_stats["total_unique_tracks"],
            "candidate_pool_size": len(candidates_df),
            "has_description": bool(description),
            "description_text": description,
            "overlap_with_voting": overlap_count,
            "promoted_from_outside_top10": promoted_count,
            "voting_mean_freq": round(voting_mean_freq, 2),
            "rerank_mean_freq": round(result_mean_freq, 2),
            "voting_artist_diversity": round(voting_artist_div * 100, 1),
            "rerank_artist_diversity": round(result_artist_div * 100, 1),
        }

        recommendations = [
            {
                "song": row.song,
                "artist": row.artist,
                "uri": row.uri,
                "count": int(getattr(row, "occurrences", 0)),
                "voting_rank": int(getattr(row, "voting_rank", 0)),
            }
            for row in result_df.itertuples(index=False)
        ]

        return jsonify({
            "recommendations": recommendations,
            "mode": mode,
            "model": llm_cfg["model"],
            "process": process_info,
        })
    except Exception as exc:
        print(f"Error in /recommend: {exc}")
        return jsonify({"error": f"Server error: {exc}"}), 500


@app.route("/spotify-login")
def spotify_login():
    client_id, _ = get_spotify_client_credentials()
    if not client_id:
        return jsonify({"error": "SPOTIFY_CLIENT_ID is not configured on the server"}), 500

    redirect_uri = get_spotify_redirect_uri()
    state = secrets.token_urlsafe(16)
    session["spotify_oauth_state"] = state

    params = {
        "client_id": client_id,
        "response_type": "code",
        "redirect_uri": redirect_uri,
        "scope": SPOTIFY_SCOPES,
        "state": state,
    }
    return redirect(f"{SPOTIFY_AUTH_URL}?{urlencode(params)}")


@app.route("/spotify-callback")
def spotify_callback():
    if request.args.get("error"):
        return redirect(url_for("index"))

    expected_state = session.pop("spotify_oauth_state", None)
    if not expected_state or expected_state != request.args.get("state"):
        return redirect(url_for("index"))

    code = request.args.get("code", "").strip()
    if not code:
        return redirect(url_for("index"))

    token_info, err = request_spotify_token(
        {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": get_spotify_redirect_uri(),
        }
    )
    if not err:
        session["spotify_token_info"] = token_info
    return redirect(url_for("index"))


@app.route("/spotify-auth-status")
def spotify_auth_status():
    return jsonify({"connected": bool(get_valid_spotify_access_token())})


@app.route("/spotify-logout", methods=["POST"])
def spotify_logout():
    session.pop("spotify_token_info", None)
    session.pop("spotify_oauth_state", None)
    return jsonify({"success": True})


@app.route("/save-playlist", methods=["POST"])
def save_playlist():
    try:
        data = request.get_json() or {}
        access_token = get_valid_spotify_access_token()
        playlist_name = data.get("playlist_name", "My Recommended Playlist")
        playlist_desc = data.get("description", "")
        track_uris = data.get("track_uris", [])

        if not access_token:
            return jsonify({"error": "Spotify account is not connected"}), 401
        if not track_uris:
            return jsonify({"error": "Missing track_uris"}), 400

        token_info = session.get("spotify_token_info", {})
        scope_set = set((token_info.get("scope") or "").split())
        can_modify_public = "playlist-modify-public" in scope_set
        can_modify_private = "playlist-modify-private" in scope_set

        if not can_modify_public and not can_modify_private:
            return jsonify(
                {"error": "Spotify token is missing playlist modification scopes."}
            ), 403

        sp = spotipy.Spotify(auth=access_token)
        user_id = sp.current_user()["id"]

        playlist_public = can_modify_public
        response = create_playlist_via_me_endpoint(
            access_token, playlist_name, playlist_public, playlist_desc
        )
        if response.status_code == 403 and playlist_public and can_modify_private:
            response = create_playlist_via_me_endpoint(
                access_token, playlist_name, False, playlist_desc
            )

        if not response.ok:
            raise SpotifyException(response.status_code, -1, response.text)

        playlist = response.json()
        playlist_id = playlist["id"]

        for i in range(0, len(track_uris), 100):
            add_resp = add_items_to_playlist_via_items_endpoint(
                access_token, playlist_id, track_uris[i : i + 100]
            )
            if not add_resp.ok:
                raise SpotifyException(add_resp.status_code, -1, add_resp.text)

        log_saved_playlist(
            playlist_name=playlist_name,
            playlist_uri=playlist["uri"],
            playlist_id=playlist_id,
            track_uris=track_uris,
            user_id=user_id,
        )

        return jsonify(
            {
                "success": True,
                "playlist_url": playlist["external_urls"]["spotify"],
                "playlist_id": playlist_id,
            }
        )
    except SpotifyException as exc:
        return jsonify({"error": f"Spotify API error ({exc.http_status}): {exc.msg}"}), exc.http_status or 500
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    get_engine()
    app.run(host="0.0.0.0", port=8080, debug=False)
