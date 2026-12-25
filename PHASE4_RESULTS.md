# Phase 4 benchmark on the supplied Spotify Tracks Dataset

Cleaning: 114,000 source rows; 89,740 valid unique track IDs.
Advanced engine: 89,740 tracks with complete four-feature vectors; 8 K-means clusters.

Unfiltered top-10 results for each default mood; default weights [3, 3, 1, 1].
Every mean distance is scored using the same chosen four-feature weighted RMS metric.

| Mood | Classic mean distance | Weighted mean distance | Clustered mean distance | Nearest two cluster candidates | Clustered vs full weighted Jaccard |
|---|---:|---:|---:|---:|---:|
| Happy | 0.0908 | 0.0172 | 0.0172 | 25,471 | 1.00 |
| Sad | 0.0970 | 0.0214 | 0.0214 | 18,177 | 1.00 |
| Calm | 0.0857 | 0.0300 | 0.0300 | 17,485 | 1.00 |
| Energetic | 0.0727 | 0.0221 | 0.0221 | 28,482 | 1.00 |

The weighted method optimizes the chosen metric, so lower distances are expected. This is not measured mood accuracy or user satisfaction. The nearest two groups happened to retain the full weighted top-10 sets for these four queries. Other custom profiles and filters may lose relevant tracks. Eight clusters is a starting design choice, not a validated optimum.

All comparisons are reproducible with python evaluate.py --dataset dataset.csv --k 10.
