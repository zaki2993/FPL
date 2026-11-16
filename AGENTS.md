# AGENTS.md — FPL

## Goal

The project predicts the points of each Premier League player.
Then it chooses the best Fantasy Premier League (FPL) team.

## Architecture

The project has 5 parts. Each part uses the output of the part before it.

```
1. fetch     download the raw data            -> data/raw/
2. build     make one table from the raw data -> data/processed/players.csv
3. features  make the model inputs            -> data/processed/features.csv
4. model     predict the points of each player -> models/
5. optimize  choose the best team             -> team for the next gameweek
```

## Data sources

| Source | What it gives |
|---|---|
| FotMob match pages (`https://www.fotmob.com/match/{id}`) | Match stats for each player: minutes, goals, assists, xG, xA, shots, tackles, saves, cards and more |
| vaastav FPL data (`https://github.com/vaastav/Fantasy-Premier-League`) | FPL data for each player and gameweek: FPL points, price, position, bonus, ownership |
| FPL API (`https://fantasy.premierleague.com/api/`) | The same FPL data, for the current season only. vaastav is often behind, so 2026/27 uses this |
| AIrsenal (`https://github.com/alan-turing-institute/AIrsenal`) | The FPL injury news ("chance of playing") of each day, for 2025/26 (from GW4) and 2026/27 |

Note: `features.py` reads the injury news directly from a local clone of AIrsenal
(`~/projects/AIrsenal/src/airsenal/data/player_attributes_history_*.csv`). The files are not in
`data/raw/`. Without the clone, `features.py` stops with an error. To fix this later, copy the
files into `data/raw/` with `fetch.py`.

- League: Premier League only (FotMob id 47).
- Seasons: 2020/21 to 2026/27.
- The rows come from vaastav: one row for each player in each gameweek. The FotMob stats are added to these rows.
- The build step joins the two sources with a table of player IDs, not with names.

## Seasons

| Seasons | Use |
|---|---|
| 2020/21 to 2024/25 | Training |
| 2025/26 | Validation (choose the model settings) |
| 2026/27 | Final test. Do not use it to train or to choose settings |

## Rules

- Never change raw data. Save each raw file once, then build tables from the saved files.
- Save FotMob pages as `.json.gz`.
- Features use only data from before the kickoff of the match.
- An empty xG or xA value from FotMob means 0. The player had no shot or chance.
- Wait 1 second between requests to a website.
- Do not add new dependencies without asking.

## Documentation

- Write all documents, comments and messages in ASD-STE100 Simplified Technical English.
- Use simple words and short sentences. Use one word for one meaning.
- Keep the documents short. Explain the "what" and the "why", not every detail.

## Layout

```
data/raw/fotmob/    FotMob match pages (.json.gz), never changed
data/raw/vaastav/   vaastav CSV files, never changed
data/raw/fpl_api/   FPL API data of the current season, one copy each day
data/processed/     tables made from the raw data
src/                scripts, one script for each part
models/             saved models
```

## Environment

- Python virtual environment: `.venv/`
- Dependencies: `requirements.txt`
