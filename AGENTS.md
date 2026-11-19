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
| fplcache (`https://github.com/Randdalf/fplcache`) | Copies of the FPL API before each deadline, from 2021: injury news, status, set-piece takers, ep_next, the real deadlines |
| vaastav git history (`fetch.py --history`) | The old copies of `fixtures.csv`: the fixture list as known at each deadline |

Clone AIrsenal into `data/raw/AIrsenal` for the daily injury news files.
Clone footP (`https://github.com/zaki2993/footP`) into `data/raw/footP` for the historical odds and fixtures.
The scripts also accept the existing clones in `~/projects/`.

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
- Features use only data from before the FPL deadline of the gameweek (the real deadline, and the
  fixture list as known at the deadline, not the final one).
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
data/raw/vaastav_history/  old fixture lists, one for each vaastav commit (fetch.py --history)
data/processed/     tables made from the raw data
src/                scripts, one script for each part
models/             saved models
```

## Test a change (src/evaluate.py)

Test each change of the model with `evaluate.evaluate(name, candidate, "squad")` before you keep it.

- Test seasons: 2021/22 to 2025/26. Each one trains only on the seasons before it.
- 6 seed groups (seeds 0-17), the same for the baseline and the change.
- Main score: the real points of a legal free-hit squad in each gameweek (the FPL Bench rule:
  100.0, 2-5-5-3, max 3 for each club, captain, automatic substitutions, official points).
  Both models get the same injury news (the fplcache chance).
- The result: BETTER (gain - 2 SE > 0 and a gain in 3 or more of 5 seasons), WORSE
  (gain + 2 SE < 0) or CAN'T TELL. CAN'T TELL is not a failure: the test cannot see the difference.
- The SE uses blocks of 5 and 10 gameweeks (the larger one). A gain below about 0.5 points a
  gameweek is often CAN'T TELL.
- A/A check (2026-11-19, `python src/evaluate.py`): the same model with other seeds, 10 splits of
  12 seed groups: 10 of 10 CAN'T TELL (gains -0.18 to +0.18, 2 SE 0.25-0.37).
- The old scores (top 20, captain, error) are printed, but do not decide. Before 2026-11-19 the
  top-20 rule decided. That rule ignored the squad rules and had low power: do not trust its DROPs.
- Write the rule before the test. Do not change it after.
- Run one heavy job at a time. Two jobs that each use all the CPU cores are each much slower.

Old tests with the top-20 rule (all DROP, not tested with the squad score yet): A opponent-adjusted
ratings, B weighted form of the last 3 matches, T1 fplcache news (`src/test_fplcache.py T1`, the
closest), X24 24 extra inputs, the market team-goals model (branch market-model).

The v4 model (`src/next_model.py`, "bsl" = the baseline + a scoring model + a line-up model):
+2.36 points a gameweek on 2022/23-2025/26 (2 SE 1.43), +3.32 on 2021/22 (a fresh check, 2 SE
1.66). Its inputs are in `data/processed/next_features.pkl` (`src/next_features.py`).
Open before live use: FotMob pages are saved 3 days after a match (the live inputs miss the
newest matches); prove the times of the odds (17:00 cutoff) and of the Transfermarkt position
and height.

## Chip timing (src/chip_test.py)

The test plays one no-chip path for each season. In each week it also solves the week with each
chip from the same state and saves the real gain. A timing rule is scored by the weeks it picks.
The rules know a double or blank week only in that week (no look ahead). Run before the
fixture history (2026-11-19): it can now use the fixture list as known at each deadline.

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
