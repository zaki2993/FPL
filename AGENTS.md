# AGENTS.md — FPL

## Goal

The project predicts the points of each Premier League player.
Then it chooses the best Fantasy Premier League (FPL) team.

## Architecture

The project has 6 parts. Each part uses the output of the part before it.

```
1. fetch     download the raw data            -> data/raw/
2. build     make one table from the raw data -> data/processed/players.csv
3. features  make the model inputs            -> data/processed/features.csv
4. model     predict the points of each player -> models/
5. optimize  choose the best team             -> team for the next gameweek
6. live      predict the coming gameweeks     -> docs/ (the public site)
```

## Data sources

| Source | What it gives |
|---|---|
| FotMob match pages (`https://www.fotmob.com/match/{id}`) | Match stats for each player: minutes, goals, assists, xG, xA, shots, tackles, saves, cards and more |
| vaastav FPL data (`https://github.com/vaastav/Fantasy-Premier-League`) | FPL data for each player and gameweek: FPL points, price, position, bonus, ownership |
| FPL API (`https://fantasy.premierleague.com/api/`) | The same FPL data, for the current season only. vaastav is often behind, so 2026/27 uses this |
| football-data.co.uk (`E0.csv`) | The betting odds of the current season. The older seasons are in footP |
| AIrsenal (`https://github.com/alan-turing-institute/AIrsenal`) | The FPL injury news ("chance of playing") of each day, for 2025/26 (from GW4) and 2026/27 |
| fplcache (`https://github.com/Randdalf/fplcache`) | Copies of the FPL API before each deadline, from 2021: injury news, status, set-piece takers, ep_next, the real deadlines |
| vaastav git history (`fetch.py --history`) | The old copies of `fixtures.csv`: the fixture list as known at each deadline |

Clone AIrsenal into `data/raw/AIrsenal` for the daily injury news files.
Clone footP (`https://github.com/zaki2993/footP`) into `data/raw/footP` for the historical odds and fixtures.
The scripts read these clones only from `data/raw/`. They use three footP files:
`extend_leagues/leagues_raw.csv`, `other_matches.csv` and `second_divisions.csv`.

- League: Premier League only (FotMob id 47).
- Seasons: 2020/21 to 2026/27.
- The rows come from vaastav (the FPL API for 2026/27): one row for each player in each fixture. The FotMob stats are added to these rows.
- The build step joins the two sources with a table of player IDs, not with names.

## Seasons

| Seasons | Use |
|---|---|
| 2020/21 to 2024/25 | Training |
| 2025/26 | Validation (choose the model settings). `next_model.py --train` also trains the production model on it |
| 2026/27 | Final test. Do not use it to train or to choose settings |

## Rules

- Never change raw data. Save each raw file once, then build tables from the saved files.
- Save FotMob pages as `.json.gz`.
- Features use only data from before the FPL deadline of the gameweek (the real deadline, and the
  fixture list as known at the deadline, not the final one).
- Known limits of the past-season features. A live run uses the fixture list of the snapshot.
  - For a match of the gameweek itself, the kickoff time is the final time. It can change after the
    deadline (largest known case: 30 minutes, 2023/24 GW1). The cup matches also use their final times.
  - The time when football-data took the opening odds is an estimate (Friday or Tuesday: 12:00 UTC in
    `features.py`, 17:00 UTC in `next_features.py`). The 17:00 cutoff is not proven yet.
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
data/raw/footP/     clone of footP: old odds, cup lists, second divisions
data/raw/AIrsenal/  clone of AIrsenal: daily injury news
data/processed/     tables made from the raw data
src/                scripts, one script for each part
models/             saved models
docs/               the public site (GitHub Pages): predictions, best team, track record
```

## Live run (src/live.py)

`python src/live.py` predicts the next 5 gameweeks and chooses the best team. It writes `docs/`.
GitHub Pages serves `docs/` as the public site.

- Run it each week before the FPL deadline. Then commit `docs/` and push.
- `src/auto_update.py` does this one time for each gameweek, in the last 24 hours before the deadline.
  A systemd user timer (`~/.config/systemd/user/fpl-update.timer`, not in git) starts it every 3 hours.
  Log: `journalctl --user -u fpl-update`. A failed run shows a desktop notification.
- football-data.co.uk allows at most 2 automated downloads a week. `fetch.odds_allowed()` counts each day
  with a download as one: at most 2 days a week (Monday to Sunday), one copy of each file a day.
- Only a live run writes `docs/history/` (one copy of each published team) and `docs/track.json`.
- `--snapshot DATE` replays a saved snapshot. `--out-dir DIR` makes a dry run when DIR is outside `docs/`
  (a folder inside `docs/` is refused). Neither changes `docs/`.
- A first run needs the raw data, the footP files and a trained model. They are not in git.
  `live.py` shows which file is missing and the command that makes it.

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
ratings, B weighted form of the last 3 matches, T1 fplcache news (the
closest; its script was removed on 2026-12-09, see git history), X24 24 extra inputs, the market team-goals model (branch market-model).

The v4 model (`src/next_model.py`, "bsl" = the baseline + a scoring model + a line-up model):
+2.36 points a gameweek on 2022/23-2025/26 (2 SE 1.43), +3.32 on 2021/22 (a fresh check, 2 SE
1.66). Its inputs are in `data/processed/next_features.pkl` (`src/next_features.py`).
Three other experts (xgb, glm_ridge, mlp_nn) were tested and not chosen. They were removed on 2026-12-09
(see git history).
Final test on 2026/27 (`src/final_test.py`, squad score, 6 seed groups). Run 1 (2026-11-21, GW1-10,
`models/eval/final_test/`): v4 692. Run 2 (2026-12-09, GW1-14, v4 without Transfermarkt,
`models/eval/final_test_gw14/`): v4 947, v3 907, ep_next 734, last5 695. v4 vs ep_next +15.2 a gameweek
(2 SE 12.7) BETTER, vs last5 BETTER, vs v3 CAN'T TELL. FPLBench GW1-14: rank 2 of 20 (Solio 965). GW11-14
alone: v3 261, v4 244 (4 gameweeks, information only). A next run needs a new output folder and a new rule.
Known limits of the live run: FotMob pages are saved 3 days after a match, so the live inputs miss the
newest matches (`live.py` prints a warning). Not proven yet: the times of the odds (17:00 cutoff).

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

The live path exists (`src/live.py`: predictions for the coming gameweeks, with the fixture list at the
deadline). It does not use the chip rule yet. The Wildcard timing is not tested yet.

## Environment

- Python virtual environment: `.venv/`
- Dependencies: `requirements.txt`
