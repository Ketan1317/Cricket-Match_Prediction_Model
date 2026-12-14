# ChaseLine

ChaseLine is a Streamlit match centre for T20 cricket. It uses scorecards, Elo, recent form and head-to-head records to predict a chase between 10.0 and 19.5 overs. Browse current and scheduled matches, review results, run manual what-if scenarios and explore the original notebook's holdout evaluation.

## Run locally

Use Python 3.11–3.13. A virtual environment is recommended.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open [localhost:8501](http://localhost:8501). With no credentials, the app opens a labeled demo with sample fixtures. The Manual Predictor can be used in either mode.

## Screenshots

![ChaseLine overview in demo mode](assets/screenshots/overview.png)

![ChaseLine match analytics in demo mode](assets/screenshots/match-analytics.png)

## Enable live scores

Create a token in [MySportmonks](https://my.sportmonks.com/) with Cricket v2 coverage. Copy `.env.example` to `.env`, set `CRICKET_MODE=live`, and paste the token into `.env`. Restart Streamlit after changing credentials. Keep `.env.example` free of credentials. Alternatively, set the values in `.streamlit/secrets.toml` and omit them from `.env`. Process environment values take precedence over `.env`, then Streamlit secrets, then defaults.

| Setting | Value |
| --- | --- |
| `CRICKET_MODE` | `live` for Sportmonks or `demo` for sample fixtures. |
| `SPORTMONKS_TOKEN` | Private Cricket v2 API token. Required for live mode. |
| `REFRESH_SECONDS` | 30 by default. Adjustable from 15–300 seconds in the match feed. |
| `HISTORY_DB` | `data/predictions.sqlite3` by default. Use a writable persistent volume in production. |
| `SPORTMONKS_SHOW_LOGOS` | Set to `true` if your license and deployment permit displaying the provider's team images. |

The adapter requests the live list with innings totals and caches the schedule for five minutes. The schedule includes up to three days of previous fixtures and seven days ahead, subject to the subscribed competitions and pagination. Feed cache and backoff are shared across app sessions within one process. During a provider error the last successful scores remain visible with their synchronization time. New forecasts pause until the feed recovers. SQLite stores observed probability snapshots while a match-feed page is open. WAL and a unique score-state key allow concurrent app sessions to write without duplicate rows. Each match has its own timeline.

For an eligible active or finished chase, **Replay earlier deliveries** fetches Sportmonks ball-by-ball data on demand. The replay orders corrected deliveries by their over and ball labels, checks for gaps and duplicates, and reconciles legal balls, runs and wickets with the innings total. Completed matches show the provider's result. Replay estimates stop before the terminal score and appear on a dashed chart. Replay estimates are excluded from the observed live SQLite timeline.

### Historical replay integrity

Replay keeps the original scaler, model and feature ordering. It rebuilds Elo, form, head-to-head and international-team membership from the dated result index at `models/replay_results.json`. Only matches that started **and finished** before the cutoff count. Cricsheet dates lack start times, so the cutoff uses the fixture's earliest possible local calendar date and excludes same-day results. This can also omit a preceding day's results for some start times. Replays before the training boundary or without a time zone or a matching result index are unavailable.

The supplied index uses the model artifact's Cricsheet archive. It can be regenerated independently of the model:

```bash
python scripts/build_replay_history.py data/all_json.zip
```

### Provider comparison

| Provider | Integration assessment |
| --- | --- |
| Sportmonks Cricket v2 | Selected for documented innings order, results, interruption state and D/L and revised-play fields. The published entry plan is €29/month before tax, with a trial and 2,000 calls per hour per endpoint. [API documentation](https://docs.sportmonks.com/v2/cricket-api) · [Plans](https://www.sportmonks.com/cricket-api/plans-pricing/) |
| CricketData/CricAPI | Offers 100 free hits per day and basic scores per innings. Its documented current-match contract has less structured chase eligibility data. At 30 seconds, 100 calls cover about 50 minutes. [API guide](https://cricketdata.org/how-to-use-cricket-data-api.aspx) · [Pricing](https://cricketdata.org/pricing/) · [Terms](https://cricketdata.org/terms-of-use/) |
| Cricbuzz via RapidAPI | Marketplace listings expose live, upcoming and recent endpoints. Confirm the listing's rights, permitted use, plan quota and scorecard schema before integrating. [Example listing](https://rapidapi.com/cricketapilive/api/cricbuzz-cricket/details) |
| ESPNcricinfo | A public, supported live API suitable for this project could not be verified. |

Sportmonks publishes separate guidance for in-product use and raw feed redistribution. Its terms address use on one domain and require rights from the relevant rights holders for images. Confirm that your provider agreement covers your deployment, storage and branding. Scores and official results are attributed to Sportmonks in live mode. The app omits a forecast when the scoring context or required metadata cannot be established. [Terms of service](https://www.sportmonks.com/terms-of-service/) · [Data use guidance](https://www.sportmonks.com/integrity-support/)

## Architecture and inference

```text
app.py → Feed → Sportmonks Cricket v2 or demo provider
              → normalized Match → validated Chase → Predictor → SQLite
app.py → presentation → Streamlit + Plotly
app.py → notebook outputs → original evaluation
```

`domain.py` validates over notation and standard chase conditions. `feed.py` isolates the provider schema and authentication from model code. `prediction.py` applies notebook aliases and retrieves Elo, last-ten smoothed form and head-to-head history. It assembles all 16 features in the saved order, applies StandardScaler, then predicts the chasing side's class-1 probability with Logistic Regression. The bowling probability is its complement. Missing team history defaults to 1500 Elo and neutral 50% smoothed rates. The manual and live pages share inference.

The original notebook's 82,888 training and 23,506 test snapshots are split chronologically at 1 January 2025. The interactive model comparison and confusion matrix use those published notebook results. ROC and calibration use the installed model and scaler on the 25,812 holdout snapshots from the artifact's recorded archive. Feature importance displays the fitted model's standardized coefficients. Test accuracy is an aggregate measure across score snapshots. Live probabilities apply to the current score. Training mainly sampled completed overs, so mid-over estimates have limited support in the holdout evaluation. Team ratings reflect the artifact's historical snapshot and ignore lineup, weather, venue and tactical changes.

The interactive diagnostics can be regenerated for a rebuilt model without fitting or changing the installed artifact:

```bash
python scripts/build_dashboard_diagnostics.py data/all_json.zip
```

### Recover the model

If you have the original trusted `models/chase_win_model.joblib`, use it. The workspace supplied with this project contained only the notebook. To rebuild the selected Logistic Regression, download the [Cricsheet all-matches JSON archive](https://cricsheet.org/downloads/) to `data/all_json.zip` or use your original copy. Then run:

```bash
pip install -r requirements-dev.txt
python scripts/rebuild_model.py data/all_json.zip
```

The script runs the original notebook's cleaning, feature generation, scaling and Logistic Regression code, without altering the notebook. It records the input SHA-256, date coverage and row counts. The supplied rebuild includes history through 14 December 2026. A different Cricsheet snapshot can change Elo, fitted weights and individual forecasts. The model page labels the original evaluation separately from a recovered artifact. Only load a trusted local Joblib artifact because deserialization executes code.

## Test

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

Tests validate scoring notation, provider responses, supported scenarios, retries and rate limits, feature ordering, parity with the notebook's prediction function, history persistence and all six Streamlit pages. Provider tests use local fixtures and mocks. Model tests require a local artifact.

### Verification on 14 December 2026

- **Authenticated Sportmonks.** The leagues, live scores, and fixtures endpoints returned HTTP 200. The token listed Twenty20 International, Big Bash League and CSA T20 Challenge, and the response advertised a rate limit of 180. The ten-day fixture window returned six scheduled matches, two abandoned matches and one finished match. The live endpoint returned zero fixtures, so in-progress forecasting and live writes against actual match traffic could not be observed.
- **Real completed replays.** Melbourne Renegades vs Perth Scorchers (70797) reconciled to 164/6 at 17.3 overs, with 46 eligible reconstructed score states. Australia vs England (71033) yielded 59 states for a target of 165. These are historical forecasts. The replay index audit reproduced the artifact's full Elo, results and head-to-head records, and regression tests checked that same-day and future results are excluded.
- **Browser verification.** Streamlit displayed the authenticated schedule and the completed Big Bash scorecard, automatically advanced its sync timestamp, and rendered the reconstruction from the real delivery feed.
- **Automated tests.** All 40 tests passed. The suite uses mocked provider failures and clock-controlled refresh and cache tests. It covers stale snapshots, HTTP 429 handling and recovery, SQLite deduplication and per-match isolation, and an automatic forecast and history write when Streamlit receives a mocked eligible live score. It deliberately avoids exhausting the real provider quota.

## Deploy

### Docker

```bash
docker build -t chaseline .
docker run --rm -p 8501:8501 --env-file .env --mount source=chaseline-data,target=/app/data chaseline
```

Include the trusted model and replay result index in the build context. The default container user writes to the mounted data directory. Keep the SQLite volume on one application instance or provide a shared database backend for a multi-replica deployment.

### Streamlit Community Cloud

Push the app, requirements, notebook and trusted model to the repository. Create a Community Cloud app with `app.py` as its entry point. For a live deployment add `CRICKET_MODE = "live"` and `SPORTMONKS_TOKEN = "..."` in the app's secrets settings. For evaluation without credentials use demo mode. Community Cloud's local disk may be replaced during redeploys, so use a deployment with persistent storage when retained history is required.

