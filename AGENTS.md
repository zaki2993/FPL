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
| fplcache (`https://github.com/Randdalf/fplcache`) | Copies of the FPL API before each deadline, from 2021: injury news, status, set-piece takers, ep_next |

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
data/raw/fplcache/  fplcache copies, one for each gameweek (fetch.py --fplcache)
data/processed/     tables made from the raw data
src/                scripts, one script for each part
models/             saved models
```

## Test a change (src/evaluate.py)

Test each change of the model with `evaluate.evaluate()` before you keep it.

- The test trains on the seasons before each test season: 2022/23, 2023/24, 2024/25 and 2025/26.
- It compares the change with the saved baseline, for each gameweek, with 3 seed groups.
- Keep rule: top-20 gain >= 0.05, gain > 2 SE, better in 3 of 4 seasons and in each seed group.
- Guards: the captain, top-5 and error scores must not get worse by more than 2 SE.
- Set the main score and the minimum gain before the test. Do not change them after.
- A test takes about 8 minutes when no other job uses the CPU.

Tests done (all DROP):

| Test | New inputs | top-20 gain |
|---|---|---|
| A | Opponent-adjusted ratings (points and xG+xA) | -0.025 |
| B | The last 3 matches, weighted form | -0.009 |
| T1 | fplcache news (`src/test_fplcache.py T1`) | +0.035 (the error score improves +0.22) |
| X24 | 24 extra inputs (BPS, defensive rate, box touches, missing teammates, ...; git stash) | +0.004 (the error score improves, top 20 does not) |

The limit of the model (2026-11-18): our top 20 scores 5.33 points per player per gameweek. A
"cheat" that knows who plays and each player's true season average scores 5.19. FPL's own model
(ep_next) scores 4.61, the most owned players 4.47. Thus more inputs give little: the rest is luck.

## Chip timing (src/chip_test.py)

The test plays one no-chip path for each season. In each week it also solves the week with each
chip from the same state and saves the real gain. A timing rule is scored by the weeks it picks.
The rules know a double or blank week only in that week (no look ahead: no saved fixture list).

| Season | Random week | Old rule | New rule (kept) | Hindsight best |
|---|---|---|---|---|
| 2022/23 | 16 | 23 | 29 | 78 |
| 2023/24 | 23 | -4 | 4 | 102 |
| 2024/25 | 31 | 40 | 49 | 106 |
| 2025/26 (not deciding) | 39 | 49 | 83 | 123 |

Next: the live path (predictions for the coming gameweeks, with the fixture list at the
deadline) and the chip rule in it. The Wildcard timing is not tested yet.

## Environment

- Python virtual environment: `.venv/`
- Dependencies: `requirements.txt`
