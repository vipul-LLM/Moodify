# Moodify

**Discover music for how you feel.**

Moodify is a content-based music discovery application built with Python, Pandas,
NumPy, scikit-learn and Streamlit. It began as a four-week collaborative
learning project for WiDS 6.0 and now includes an end-to-end recommendation
engine, a web interface and personal feedback controls.

## Features

- Pick Happy, Sad, Calm or Energetic and get ranked track recommendations.
- Filter by genre, popularity and result count; avoid repeated tracks or artists.
- Compare Classic two-feature distances with Advanced four-feature weighted
  distance and optional K-means candidate search.
- Customize the target and weight of valence, energy, danceability and acousticness.
- Save favorites, like or hide tracks, and undo feedback from your library.
- Adapt the effective mood profile using explicit feedback for the selected mood.
- Export/import a portable JSON library containing favorite track IDs, feedback
  and custom mood targets and weights. No authentication or server database is
  required; session data is not automatically saved after closing the app.
- Inspect feature targets, recommendation scores, cluster centroids and ranking
  comparisons; export recommended track metadata as CSV.
- Open supported track IDs on Spotify. Moodify does not stream audio or use a
  live Spotify API.

## Quick start

Python 3.12 is recommended. Open this repository in VS Code and run:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

If activation is blocked, use `.\.venv\Scripts\python.exe` instead of
`python` for the install and run commands. Open the local address Streamlit
prints in the terminal.

The bundled `examples/demo.csv` contains **fictional** tracks. The app labels
demo mode clearly and disables demo Spotify links. To use a real catalogue,
upload your CSV in the sidebar or place it at `dataset.csv` next to `app.py`.

## Data

The project uses column names from the
[Spotify Tracks Dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset)
([Kaggle listing](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)).
Review source terms before using or distributing any dataset. The real dataset
is not distributed in this repository. The app accepts CSVs up to 32 MB and
200,000 rows. Required columns: `track_id`, `track_name`, `artists`,
`valence`, `energy`. Additional columns: `danceability`, `acousticness`,
`track_genre`, `popularity`.

On the provided catalogue, cleaning removed one invalid metadata record and
24,259 duplicate track IDs from 114,000 input rows, retaining 89,740 tracks.
Duplicated IDs preserve the first usable metadata and combined genre labels.
If an additional feature is missing or invalid, that track remains eligible in
Classic mode but is excluded from Advanced mode.

## How it works

```
CSV catalogue → cleaning & genre merging → complete audio feature vectors
                                            ↓
       mood target + optional feedback → weighted scoring / cluster search
                                            ↓
                      preference filters + diversity → ranked results
```

The starting Advanced targets are hypotheses, not verified mood labels.

| Mood | Valence | Energy | Danceability | Acousticness |
|---|---:|---:|---:|---:|
| Happy | 0.80 | 0.75 | 0.70 | 0.30 |
| Sad | 0.20 | 0.25 | 0.35 | 0.75 |
| Calm | 0.60 | 0.20 | 0.40 | 0.80 |
| Energetic | 0.60 | 0.90 | 0.75 | 0.20 |

The weighted RMS distance is
`sqrt(sum(w_i * (x_i - t_i)^2) / sum(w_i))`, with default weights
`[3, 3, 1, 1]`. A weight of zero excludes that feature.

K-means uses eight clusters (or fewer if needed), fixed seed 42, five initial
centroid selections, and a four-feature, unweighted training geometry.
Optional clustered retrieval ranks only tracks in the nearest weighted
cluster centers. Full-catalogue retrieval remains the default; cluster
restriction may omit relevant tracks.

When feedback adaptation is enabled, the effective target moves toward liked
tracks and away from hidden tracks for the current mood. The conservative
adjustment strength grows with the available feedback count and is bounded.
The explicit saved mood profile is not overwritten. Hidden track IDs are
excluded from retrieval until restored.

See [Phase 4 benchmark results](PHASE4_RESULTS.md). The reported target-distance
metrics quantify adherence to chosen features, not verified mood accuracy or
listener satisfaction. An automatically learned preference model based on
long-term listening histories is outside the current scope.

## Architecture

| File | Role |
|---|---|
| `app.py` | Streamlit interface and session state |
| `moodify/engine.py` | Data cleaning, classic scoring, shared filtering and ranking |
| `moodify/advanced.py` | Weighted recommendations and K-means |
| `moodify/personalization.py` | Favorites, mood feedback and validated JSON export/import |
| `main.py` | Optional classic command-line interface |
| `evaluate.py` | Offline comparison of classic, weighted and clustered retrieval |
| `tests/` | Engine, preferences, personalized feedback and Streamlit integration tests |

## Testing

```powershell
python -m unittest discover -s tests -v
```

Run the benchmark on the real dataset locally:

```powershell
python evaluate.py --dataset dataset.csv --k 10
```

The automated suite tests ranking, cleaning, cluster reproducibility, filter
behavior, personalization, data validation, and app interactions. The actual
catalogue was separately tested with 89,740 usable tracks.

## Deploy on Streamlit Community Cloud

1. Open [Streamlit Community Cloud](https://share.streamlit.io/), sign in and
   connect the GitHub account that owns this repository.
2. Choose **Create app** and the existing-app option.
3. Repository: `vipul-LLM/Moodify`.
4. Branch: `main`.
5. Main file path: `app.py`.
6. Use Python 3.12. No API secrets are needed. Choose an available app URL
   and click Deploy.

The public app starts in synthetic demo mode. Visitors can upload a permitted
catalogue. To make real data the default for a public deployment, first confirm
the source license and authorized redistribution arrangements. Do not commit
private datasets, API keys, exported personal libraries, or other secrets.

Uploaded data is processed on the Streamlit host and bounded resource caches
may hold catalogues in memory. No server-side account or listening-history
database is created. Do not upload confidential data to the public app.
Personal favorites and feedback remain session-local unless you export them.

## Project scope

Built as an educational prototype by the Moodify project team, based on the
WiDS 6.0 curriculum. The code is available publicly for portfolio review;
the source dataset is not redistributed.
