# PLAN.md — FPL

## Step 1: Get the data (`src/fetch.py`)
- [ ] Download all Premier League match pages from FotMob, 2020/21 to 2026/27.
- [ ] Download the vaastav files for the same seasons (`gws/merged_gw.csv`, `players_raw.csv`, `teams.csv`, `fixtures.csv`).
- [ ] Download the FPL API data for 2026/27, because vaastav is behind.
- [ ] Check: each full season has 380 matches and 38 gameweeks.
- [ ] Check a sample of matches against the FotMob website.

## Step 2: Build the player table (`src/build.py`)
- [ ] Use the vaastav list for the rows: one row for each player in each gameweek. This keeps the players who did not play (0 minutes).
- [ ] Remove duplicate rows (same player and same fixture). vaastav 2025/26 has 10 duplicate rows, for Kroupi and Gannon-Doak.
- [ ] Remove the manager rows (position `AM`). vaastav 2024/25 has 322 of them.
- [ ] Use one row for each player and fixture. A double gameweek has 2 rows for a player.
- [ ] For 2026/27, use the FPL API data, not vaastav.
- [ ] From FotMob: minutes, goals, assists, xG, xA, npxG, xGOT, shots, chances created, tackles, interceptions, clearances, recoveries, saves, goals conceded, cards.
- [ ] From vaastav: FPL points, price, position, bonus, ownership.
- [ ] Make a table of player IDs: the FotMob player ID and the vaastav player ID for each player. The FPL `code` is the same as the FotMob `optaId`.
- [ ] Join the two sources with this ID table, not with names.
- [ ] Join the matches with the season and the home and away teams, not with the kickoff time.
- [ ] Keep the FPL stats and the FotMob stats in separate columns. The two sources count some stats in a different way (for example, assists).
- [ ] Get the cards from the FotMob events. FotMob `goals_conceded` is for goalkeepers only.
- [ ] Check: write a list of the players that do not join, and fix them in the ID table.
- [ ] Check: write a list of the rows where the vaastav minutes and the FotMob minutes are different by more than 5. There are about 14 of them.

## Step 3: Make the features (`src/features.py`)
- [ ] Make these inputs: recent form, minutes, xG/xA, fixture difficulty, home or away, price.
- [ ] Use only data from before each match.

## Step 4: Train the model (`src/model.py`)
- [ ] Target: the FPL points of the player in the next match.
- [ ] Start with LightGBM. Try a neural network after.
- [ ] Validate on 2025/26.
- [ ] Note: in 2025/26, FPL added points for defensive contributions. Give the model the season as an input.

## Step 5: Choose the team (`src/optimize.py`)
- [ ] Choose the 15 players with the highest predicted points, with `pulp`.
- [ ] Rules: £100m budget, 2 GK / 5 DEF / 5 MID / 3 FWD, max 3 players from one club.

## Step 6: Final test
- [ ] Test once on 2026/27.
