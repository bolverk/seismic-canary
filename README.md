# 🐤 Seismic Canary

**Public-data seismic event monitoring for Iran and surrounding region.**

Seismic Canary automatically monitors publicly available seismic events, computes interpretable explosion-vs-earthquake diagnostic features, and presents transparent evidence records — without making unsupported claims about nuclear tests.

## What This Does

- Ingests seismic events from the USGS and EMSC FDSN APIs every 30 minutes
- Monitors Iran, Iraq, Turkey, Armenia, Azerbaijan, Turkmenistan, Israel, Lebanon, and the Persian Gulf
- Computes seismic features: P/S amplitude ratio, mb-Ms, spectral characteristics
- Applies a transparent rule-based anomaly model with interpretable scores
- Presents all evidence in a Streamlit dashboard with maps, tables, and detail pages
- Clearly separates: observed data → derived features → model predictions → interpretation

## What This Does NOT Claim

⚠️ **An explosion-like seismic signature does NOT establish that an event was nuclear.**

This system:
- Cannot confirm the nuclear nature of any event (requires radionuclide detection)
- Cannot distinguish nuclear from conventional explosions seismically
- Does not replace the CTBTO's comprehensive monitoring system
- Reports observations and statistical anomalies, not intelligence assessments

## Architecture

```
┌─────────────────────────────────────────────────┐
│              Data Sources                         │
│  USGS FDSN API → Event catalog                  │
│  EMSC FDSN API → Event catalog (+ explosions)   │
│  IRIS/ORFEUS   → Waveforms, Station metadata    │
└────────────────────┬────────────────────────────┘
                     │
         ┌───────────┴───────────┐
         │  GitHub Actions       │
         │  (every 30 minutes)   │
         │                       │
         │  1. Fetch new events  │
         │  2. Deduplicate       │
         │     (cross-provider)  │
         │  3. Extract features  │
         │     (waveform P/S,SNR)│
         │  4. Score anomalies   │
         │  5. Save to Parquet   │
         └───────────┬───────────┘
                     │
         ┌───────────┴───────────┐
         │  `data` branch:       │
         │  data/events.parquet  │
         └───────────┬───────────┘
                     │
         ┌───────────┴───────────┐
         │  Streamlit Dashboard  │
         │                       │
         │  • Interactive map    │
         │  • Event table        │
         │  • Event detail pages │
         │  • Alert display      │
         │  • Methodology docs   │
         └───────────────────────┘
```

## Quick Start

### Local Development

```bash
# Clone the repository
git clone <repo-url>
cd iran_underground_nuclear_experiment_monitor

# Create virtual environment
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows

# Install dependencies
pip install -r requirements.txt

# Optional (keeps the install light): install CPU-only PyTorch first, then
# requirements — seisbench would otherwise pull the ~1.5 GB CUDA wheels
# pip install torch --index-url https://download.pytorch.org/whl/cpu
# pip install -r requirements.txt

# Run tests
pytest tests/ -v

# Run the dashboard
streamlit run app.py

# Fetch initial data
python scripts/update_events.py --days 30
```

### Deploy to Streamlit Community Cloud

1. Push repository to GitHub (public repo)
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub account
4. Select repository and `app.py` as entrypoint
5. Deploy

The GitHub Actions workflow updates the event dataset every 30 minutes and
publishes it to a dedicated `data` branch (see below). The dashboard fetches
the dataset from that branch, falling back to the snapshot bundled on `main`.

## Project Structure

```
.
├── app.py                          # Streamlit dashboard entrypoint
├── requirements.txt                # Pinned Python dependencies
├── pages/
│   └── methodology.py             # In-app documentation page
├── src/
│   ├── config.py                  # Centralized configuration
│   ├── ingestion/
│   │   ├── seismic.py            # FDSN base + USGS event ingestion
│   │   ├── emsc.py               # EMSC event ingestion (+ explosion types)
│   │   ├── stations.py           # FDSN station discovery
│   │   └── providers.py          # Multi-sensor interfaces (future)
│   ├── processing/
│   │   ├── events.py            # Event schema & Parquet storage
│   │   ├── features.py          # Spectral analysis & feature extraction
│   │   ├── waveforms.py         # Phase picking (SeisBench) & P/S measurement
│   │   ├── enrich.py            # Per-run waveform enrichment orchestration
│   │   └── timeline.py          # Event lifecycle tracking
│   └── models/
│       ├── anomaly.py           # Rule-based anomaly model
│       ├── alerts.py            # Alert generation system
│       └── evidence.py          # Multi-sensor evidence model
├── scripts/
│   ├── update_events.py          # Scheduled data pipeline
│   ├── validate_model.py         # Model performance validation
│   └── reproduce_event.py        # Assessment reproducibility tool
├── data/
│   └── events.parquet            # Bundled snapshot / fallback dataset
├── tests/                         # Comprehensive test suite
└── .github/workflows/
    └── update-data.yml           # Scheduled ingestion (every 30 min)
```

## Data Branch

Scheduled updates publish `data/events.parquet` to a dedicated orphan `data`
branch rather than committing to `main` every 30 minutes. This keeps code
history readable and stops pull-request branches falling hundreds of data
commits behind. The dashboard loads whichever copy is fresher — the `data`
branch or the snapshot bundled on `main` — so it stays correct during the
migration and if the remote copy is unavailable. Set
`SEISMIC_CANARY_EVENTS_URL` to override the dataset URL, or to an empty
string to use only the bundled snapshot.

The snapshot on `main` is a fallback and seed; it is no longer updated by
the workflow once the `data` branch exists. It can be removed in a later
cleanup once the data branch has soaked.

## Data Sources

| Source | Provides | Access |
|--------|----------|--------|
| [USGS FDSN Event API](https://earthquake.usgs.gov/fdsnws/event/1/) | Event metadata | Public |
| [EMSC Seismic Portal](https://www.seismicportal.eu/fdsnws/event/1/) | Event metadata, incl. explosions | Public |
| [IRIS FDSN Waveform](https://service.iris.edu/fdsnws/) | Seismic waveforms | Public |
| [FDSN Station Service](https://www.fdsn.org/webservices/) | Station metadata | Public |
| [SeisBench](https://github.com/seisbench/seisbench) | Pretrained phase picker (EQTransformer) | Open source |

## Anomaly Model

The rule-based model (version `baseline-001`) assesses each event on:

| Feature | Explosion-like when... | Weight |
|---------|----------------------|--------|
| Depth | < 5 km | 25% |
| P/S Ratio | log₁₀(P/S) > 0.5 | 25% |
| mb - Ms | > 1.0 | 20% |
| Source mechanism | Catalog "explosion", no moment tensor | 20% |
| Location | Within ~20 km of a known explosion site | 10% |

**Alert Levels:**
- **Level 0** — Ordinary: Consistent with tectonic earthquake
- **Level 1** — Unusual: Some anomalous features
- **Level 2** — Probable Explosion: either the catalog classified the event as
  an explosion, or it sits within ~20 km of a known explosion site at a
  non-deep depth, or the explosion score is ≥ 0.6 *and* at least one
  discriminant other than catalog depth agrees (P/S, mb-Ms, or a catalog
  "explosion" classification)
- **Level 3** — Corroborated: Multi-sensor evidence (future)
- **Level -1** — Insufficient Data

## Reproducibility

Every assessment is traceable to source data and model version:

```bash
# Reproduce any event's assessment
python scripts/reproduce_event.py <event_id>
```

## Future Roadmap

The architecture supports adding:
- Infrasound detection and event association
- Satellite SAR/optical change detection (Sentinel-1/2)
- GNSS displacement measurements
- Radionuclide observations (when publicly available)
- Bayesian evidence fusion across modalities

## Testing

The test suite runs offline with mocked providers:

```bash
pip install pytest pandas numpy pyarrow requests
python -m pytest tests/ -q
```

Tests that need ObsPy/SeisBench skip automatically when those optional
dependencies are not installed. The scheduled data workflow installs the
full requirements and runs the suite before committing updated data.

## Contributing

Contributions welcome. Key principles:
- Never hide uncertainty or missing data from the user
- Every measurement must link to its source
- No unexplained "black box" scoring
- Test everything offline with mocked data

## Author

Created by **Almog Yalinewich**.

## License

MIT License. See [LICENSE](LICENSE).
