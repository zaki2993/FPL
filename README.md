# FPL Predictions

This project predicts the points of each Premier League player. Then it picks the best Fantasy Premier League (FPL) squad for the next gameweek.

**Open the site: https://zaki2993.github.io/FPL/**

The site is free. You do not need an account or an install. It works on a phone and on a computer.

## What the site shows

- **Best team.** The best legal squad of 15 players for the next gameweek. It shows the 11 starters, the bench, the captain and the vice-captain. It also shows a track record: the predicted points, the real points and the FPL average of each finished gameweek.
- **All players.** The predicted points of each player for the next 5 gameweeks. You can search the list and filter it by position.
- **Fixtures.** The opponents and the predicted points of each club for the next 5 gameweeks.

The footer of the site shows when the predictions were made.

## How it works

1. The scripts download the data: match statistics from FotMob, FPL data, injury news and betting odds.
2. A model predicts the points of each player in each match. It combines LightGBM models and statistical models. It uses only data from before the FPL deadline. `AGENTS.md` lists the few small known limits: the kickoff times of past seasons, the times of the odds and the cup matches.
3. An optimizer picks the squad with the most predicted points. It follows the FPL rules: a budget of 100.0 million, 2 goalkeepers, 5 defenders, 5 midfielders, 3 forwards, and not more than 3 players from one club.

No model is right every week, and FPL has luck. The track record shows the real points of each team that the site published. `AGENTS.md` has the tests of the model on past seasons.

## Run it yourself

You do not need this to use the site. It is for people who want to run the model on their own computer.

**Read this first.** Three sources limit the automated use of their data:

- FotMob forbids robots and bulk retrieval without its written consent (its terms, section "Data usage & scraping").
- football-data.co.uk is for private individuals, for personal betting and academic research. It allows manual download or at most 2 automated downloads a week. It is not for commercial or AI data training projects.
- The FPL terms restrict automated extraction of data from the game.

`src/fetch.py` downloads more than 2,400 FotMob match pages and 1 odds file. A default run of `src/live.py` (without `--no-fetch`) downloads new FotMob pages and up to 2 odds files. The setup below can make 3 odds downloads in one week. Run these scripts only if you have the right to do so. This repository has no FotMob data.

You need Python 3.14, git and about 2 GB of free disk space. LightGBM needs the OpenMP runtime. Most Linux systems have it. A minimal system needs the package `libgomp`. The code is tested on Linux. The first full run takes a long time. The downloads alone need more than 40 minutes: the history has more than 2,400 match pages, and the scripts wait 1 second between requests to a website.

To install the packages and see the options:

```
git clone https://github.com/zaki2993/FPL.git
cd FPL
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python src/live.py --help
```

The data and the trained model are not in git. To make them, run these commands in this order:

```
git clone https://github.com/zaki2993/footP data/raw/footP                      # the old odds and cup lists
git clone https://github.com/alan-turing-institute/AIrsenal data/raw/AIrsenal   # the injury news of 2025/26 and 2026/27
.venv/bin/python src/fetch.py               # download the raw data
.venv/bin/python src/build.py               # make the tables
.venv/bin/python src/features.py            # make the model inputs, part 1
.venv/bin/python src/fplcache_features.py   # part 2
.venv/bin/python src/next_features.py       # part 3
.venv/bin/python src/next_model.py --train  # train the model
.venv/bin/python src/live.py                # predict, choose the team and write docs/
```

If a file is missing, `live.py` shows which file and which command makes it. `AGENTS.md` describes each script. To report a bug, open an issue.

## Data

This repository has no raw third-party data. The scripts download it to `data/` on your computer.

- FPL API (`fantasy.premierleague.com/api`): players, prices, fixtures and deadlines.
- vaastav (`github.com/vaastav/Fantasy-Premier-League`): FPL data of past seasons. It asks for a link back when you use the data on a website. The site has this link.
- FotMob (`fotmob.com`): match statistics of each player.
- football-data.co.uk: betting odds.
- fplcache (`github.com/Randdalf/fplcache`) and AIrsenal (`github.com/alan-turing-institute/AIrsenal`): injury news.
- footP (`github.com/zaki2993/footP`): the old odds and cup lists.

The FotMob pages are not in this repository. Each source has its own terms. Read them before you download data. The folder `docs/` has the files of the site and the output of the model: the predictions, the best team and the track record. It also has some FPL fields that the site shows: the name, club, position, price and injury news of each player.

## License

The MIT license in `LICENSE` covers the code and the documents of this repository. It does not cover the FPL fields in `docs/` or data from other sources. Their owners keep their rights. The Barlow fonts in `docs/fonts/` use the SIL Open Font License. See `docs/fonts/OFL.txt`.

This project is not affiliated with the Premier League, FPL or FotMob. The predictions are not advice.
