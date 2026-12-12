# Playlist_Recommender_LLM_Rerangking

Pengembangan dari paper **A Language Model-Based Playlist Generation Recommender System** (Charolois-Pasqua et al., RecSys '25) oleh **Kelompok 5** dengan mengganti mekanisme *Frequency Voting* menjadi **Metadata-aware LLM Reranking menggunakan GPT-OSS (via OpenAI-compatible API)**.

## Struktur Folder
- `config.yaml` — Konfigurasi path model Zenodo, embeddings, dataset MPD, dan model Llama.
- `prompts/` — Template prompt untuk 3 skenario LLM (`rerank_metadata.txt`, `generate_title_only.txt`, `generate_title_metadata.txt`).
- `src/` — Modul inti:
  - `data_store.py` — Lookup cepat metadata playlist & lagu (hanya untuk Top-50 playlist) via SQLite atau CSV.
  - `retriever.py` — Retrieval Top-50 playlist dengan model FT-C, baseline *Voting*, serta deduplikasi & penyaringan kandidat untuk menghemat token Llama.
  - `llama_reranker.py` — Reranking kandidat dengan Llama (`langchain-ollama`) + validasi anti-halusinasi terhadap daftar kandidat.
  - `metrics.py` — `HIT@N`, `Precision@N`, `Recall@N`, `MRR@N`, `R-Precision`, `NDCG@N`, `ArtistDiversity@N`, `MeanOccurrences`, `OutputValidity`, dan `RankingConsistency`.
- `scripts/` — Skrip eksekusi:
  - `prepare_mpd_kaggle.py` — (Offline, sekali jalan) Mengunduh `himanshuwagh/spotify-million` via `kagglehub` dan mengindeksnya ke SQLite.
  - `build_sqlite_index.py` — (Opsional) Jika sudah punya folder CSV MPD, mengindeks CSV tersebut ke SQLite.
  - `run_batch_experiment.py` — Menjalankan eksperimen evaluasi pada test set (`subset_22.yml`).
  - `evaluate.py` — Menghitung dan membandingkan metrik `FT-C + Voting` vs `FT-C + GPT-OSS Reranking`.
  - `recommend_online.py` — Mode interaktif online untuk input judul playlist baru dari user.

## Persiapan
1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Siapkan API Key untuk GPT-OSS (tanpa download model lokal):**
   Gunakan endpoint OpenAI-compatible seperti **Groq** (`https://api.groq.com/openai/v1`, model `openai/gpt-oss-20b`) atau **OpenRouter** (`https://openrouter.ai/api/v1`).
   Isi `reranker.api_key` di `config.yaml`, atau set di PowerShell:
   ```powershell
   $env:GROQ_API_KEY="gsk_..."
   ```
3. **Siapkan aset Zenodo:**
   - Unduh `playlist-generation.zip` dari [Zenodo 15837980](https://zenodo.org/records/15837980), lalu letakkan folder model FT-C dan file `.pkl` embeddings ke `assets/zenodo/` (sesuaikan path di `config.yaml`).

## Cara Menjalankan
1. **(Sekali jalan) Unduh & indeks dataset MPD asli dari Kaggle (`himanshuwagh/spotify-million`):**
   ```bash
   python scripts/prepare_mpd_kaggle.py
   ```
   *(Atau jika sudah punya CSV MPD, jalankan `python scripts/build_sqlite_index.py`.)*
2. **Jalankan eksperimen pada Test Set (`subset_22.yml`):**
   ```bash
   python scripts/run_batch_experiment.py
   # Tambahkan --include-direct-llm jika ingin menguji skenario Title-only & Title+Metadata juga
   ```
3. **Jalankan Evaluasi Perbandingan (`Voting` vs `GPT-OSS Reranking`):**
   ```bash
   python scripts/evaluate.py
   ```
   Hasil perbandingan tersimpan di `outputs/evaluation_comparison.csv` dan `outputs/evaluation_report.json`.
4. **Jalankan Mode Online (Input User Bebas):**
   ```bash
   python scripts/recommend_online.py
   ```
