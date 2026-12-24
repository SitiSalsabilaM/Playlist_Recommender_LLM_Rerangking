let spotifyConnected = false;
let currentPlaylistName = '';
let currentDescription = '';
let currentRecommendations = [];

function getSpotifyIconUrl() {
    const results = document.getElementById('results');
    return results ? (results.dataset.spotifyIcon || '') : '';
}

function updateSpotifyUI() {
    const section = document.getElementById('spotify-section');
    const authBtn = document.getElementById('auth-button');
    const logoutBtn = document.getElementById('logout-button');
    const saveBtn = document.getElementById('save-button');
    const status = document.getElementById('spotify-status');

    if (!section || !authBtn || !logoutBtn || !saveBtn || !status) return;

    section.classList.add('active');

    if (spotifyConnected) {
        authBtn.style.display = 'none';
        logoutBtn.style.display = 'block';
        saveBtn.style.display = currentRecommendations.length > 0 ? 'block' : 'none';
        status.textContent = '✓ Connected to Spotify';
        return;
    }

    authBtn.style.display = 'block';
    logoutBtn.style.display = 'none';
    saveBtn.style.display = 'none';
    status.textContent = 'Connect your Spotify account to save playlists';
}

function authorizeSpotify() {
    window.location.href = '/spotify-login';
}

async function fetchSpotifyAuthStatus() {
    try {
        const res = await fetch('/spotify-auth-status');
        const data = await res.json();
        spotifyConnected = Boolean(res.ok && data.connected);
    } catch {
        spotifyConnected = false;
    }
    updateSpotifyUI();
}

async function disconnectSpotify() {
    try {
        const res = await fetch('/spotify-logout', { method: 'POST' });
        if (!res.ok) {
            alert('Error disconnecting Spotify.');
            return;
        }
        spotifyConnected = false;
        updateSpotifyUI();
    } catch {
        alert('Error disconnecting Spotify.');
    }
}

async function savePlaylistToSpotify() {
    if (!spotifyConnected || !currentPlaylistName || currentRecommendations.length === 0) {
        alert('Missing playlist data');
        return;
    }

    const saveBtn = document.getElementById('save-button');
    if (!saveBtn) return;

    saveBtn.disabled = true;
    saveBtn.textContent = 'Saving...';

    try {
        const res = await fetch('/save-playlist', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                playlist_name: currentPlaylistName,
                description: currentDescription,
                track_uris: currentRecommendations.map(r => r.uri)
            })
        });

        const data = await res.json();
        if (res.ok && data.playlist_url) {
            window.open(data.playlist_url, '_blank');
            alert('Playlist saved successfully!');
        } else {
            alert('Error saving playlist: ' + (data.error || 'Unknown error'));
        }
    } catch (err) {
        alert('Error saving playlist: ' + err.message);
    } finally {
        saveBtn.disabled = false;
        saveBtn.textContent = 'Save Playlist';
    }
}

async function ask() {
    const input = document.getElementById('q');
    const descInput = document.getElementById('desc');
    const generateBtn = document.getElementById('generate-btn');
    const recTitle = document.getElementById('rec-title');
    const processPanel = document.getElementById('process-panel');
    const results = document.getElementById('results');

    if (!input || !recTitle || !results) return;

    const q = input.value.trim();
    const desc = descInput ? descInput.value.trim() : '';
    if (!q) return;

    currentPlaylistName = q;
    currentDescription = desc;
    recTitle.textContent = 'Generating recommendations (FT-C + LLM Reranking)...';
    if (processPanel) {
        processPanel.classList.remove('active');
        processPanel.innerHTML = '';
    }
    results.innerHTML = '';
    if (generateBtn) generateBtn.disabled = true;

    try {
        const url = `/recommend?playlist_name=${encodeURIComponent(q)}&description=${encodeURIComponent(desc)}`;
        const res = await fetch(url);
        const data = await res.json();

        if (!res.ok || data.error) {
            recTitle.textContent = data.error || 'Error fetching recommendations.';
            return;
        }

        currentRecommendations = data.recommendations;
        const modeLabel = data.mode === 'llm_reranking'
            ? `LLM Reranking (${data.model})`
            : 'Voting Fallback (API key belum diset)';
        recTitle.textContent = `Top 10 recommendations for "${q}" [${modeLabel}].`;
        updateSpotifyUI();
        if (data.process) {
            renderProcessPanel(data.process, data.mode);
        }
        render(data.recommendations);
    } catch {
        recTitle.textContent = 'Unexpected error.';
    } finally {
        if (generateBtn) generateBtn.disabled = false;
    }
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text ?? '';
    return div.innerHTML;
}

function renderProcessPanel(p, mode) {
    const panel = document.getElementById('process-panel');
    if (!panel) return;

    const ctxBadge = p.has_description
        ? `<span class="context-pill">Dengan Deskripsi Pengguna</span>`
        : `<span class="context-pill no-desc">Tanpa Deskripsi (Title-only)</span>`;

    const step3Class = p.has_description ? 'process-step step-highlight' : 'process-step step-highlight-nodir';

    const descExplanation = p.has_description
        ? `Retrieval FT-C (Langkah 1 &amp; 2) tetap menghasilkan <strong>${p.candidate_pool_size} kandidat</strong> yang sama dari judul. Namun pada tahap <strong>LLM Reranking</strong>, deskripsi <em>"${escapeHtml(p.description_text)}"</em> ikut dinilai bersama metadata lagu (artis, album, durasi, playlist asal), sehingga urutan Top-10 bergeser (<strong>${p.promoted_from_outside_top10} lagu</strong> di luar Top-10 Voting naik peringkat).`
        : `Deskripsi kosong, sehingga LLM menilai <strong>${p.candidate_pool_size} kandidat</strong> hanya berdasarkan kesesuaian <strong>judul playlist</strong> + metadata lagu (<strong>${p.promoted_from_outside_top10} lagu</strong> di luar Top-10 Voting naik peringkat). Tambahkan deskripsi untuk menggeser urutan sesuai mood/aktivitas spesifik.`;

    const modeNote = mode === 'llm_reranking'
        ? descExplanation
        : `Saat ini sistem berjalan pada <strong>Voting Fallback</strong> (mengurutkan murni berdasarkan frekuensi kemunculan tertinggi).`;

    panel.innerHTML = `
        <div class="process-panel-header">
            <span class="process-panel-title">Transparansi Perhitungan &amp; Perbandingan (Voting vs LLM Reranking)</span>
            ${ctxBadge}
        </div>
        <div class="process-steps">
            <div class="process-step">
                <strong>1. Semantic Retrieval (FT-C + Cosine Similarity):</strong>
                Judul diubah menjadi vektor <strong>${p.embedding_dim} dimensi</strong>, lalu dibandingkan ke <strong>${p.total_indexed_playlists.toLocaleString('id-ID')}</strong> playlist untuk mengambil <strong>Top-${p.retrieved_playlists_k}</strong> playlist (rentang skor cosine: <strong>${p.min_similarity.toFixed(4)} – ${p.max_similarity.toFixed(4)}</strong>).
            </div>
            <div class="process-step">
                <strong>2. Deduplikasi &amp; Voting Baseline:</strong>
                <strong>${p.total_raw_tracks.toLocaleString('id-ID')} lagu</strong> dari Top-${p.retrieved_playlists_k} playlist dideduplikasi menjadi <strong>${p.total_unique_tracks.toLocaleString('id-ID')} lagu unik</strong>, lalu disaring menjadi <strong>${p.candidate_pool_size} kandidat</strong> untuk LLM. Metode Voting mengurutkan murni berdasarkan frekuensi (rata-rata Top-10 Voting: <strong>${p.voting_mean_freq}</strong>).
            </div>
            <div class="${step3Class}">
                <strong>3. Metadata-Aware LLM Reranking &amp; Dampak Deskripsi:</strong>
                ${modeNote}
            </div>
        </div>
        <div class="metrics-grid">
            <div class="metric-card">
                <div class="metric-label">Lagu Non-Populer Diangkat</div>
                <div class="metric-value">${p.promoted_from_outside_top10} / 10 lagu</div>
                <div class="metric-sub">${p.overlap_with_voting} lagu sama dgn Top-10 Voting</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Rata-rata Frekuensi (Bias Populer)</div>
                <div class="metric-value">${p.voting_mean_freq} → ${p.rerank_mean_freq}</div>
                <div class="metric-sub">Voting vs LLM Reranking</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Artist Diversity@10</div>
                <div class="metric-value">${p.voting_artist_diversity}% → ${p.rerank_artist_diversity}%</div>
                <div class="metric-sub">Voting vs LLM Reranking</div>
            </div>
        </div>
    `;
    panel.classList.add('active');
}

function render(recs) {
    const ul = document.getElementById('results');
    if (!ul) return;

    const iconUrl = getSpotifyIconUrl();
    ul.innerHTML = '';

    recs.forEach((r, i) => {
        const li = document.createElement('li');
        li.innerHTML = `<div class="song-info"><span class="song-title">${i + 1}. ${r.song}</span><span class="song-artist">— ${r.artist}</span></div>`;

        const actions = document.createElement('div');
        actions.className = 'song-actions';

        if (r.voting_rank > 0) {
            const badge = document.createElement('span');
            const isTop10Voting = r.voting_rank <= 10;
            badge.className = isTop10Voting ? 'popularity-badge' : 'popularity-badge niche';
            badge.textContent = `Populer#${r.voting_rank} (${r.count})`;
            badge.title = `Peringkat di metode Voting: #${r.voting_rank} (muncul di ${r.count} dari 50 playlist mirip)`;
            actions.appendChild(badge);
        }

        const btn = document.createElement('button');
        btn.className = 'play-button';
        btn.innerHTML = `<img src="${iconUrl}" alt="Play on Spotify">`;
        btn.onclick = () => {
            if (r.uri) {
                window.open(`https://open.spotify.com/track/${r.uri.split(':').pop()}`, '_blank');
            }
        };

        actions.appendChild(btn);
        li.appendChild(actions);
        ul.appendChild(li);
    });
}

document.addEventListener('DOMContentLoaded', () => {
    const input = document.getElementById('q');
    const generateBtn = document.getElementById('generate-btn');
    const authBtn = document.getElementById('auth-button');
    const logoutBtn = document.getElementById('logout-button');
    const saveBtn = document.getElementById('save-button');

    if (input) {
        input.addEventListener('keydown', (event) => {
            if (event.key === 'Enter') ask();
        });
    }
    if (generateBtn) generateBtn.addEventListener('click', ask);
    if (authBtn) authBtn.addEventListener('click', authorizeSpotify);
    if (logoutBtn) logoutBtn.addEventListener('click', disconnectSpotify);
    if (saveBtn) saveBtn.addEventListener('click', savePlaylistToSpotify);

    fetchSpotifyAuthStatus();
});
