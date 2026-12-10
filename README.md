# FPL Forecast

[![Open the site](https://img.shields.io/badge/site-open%20FPL%20Forecast-2e7d32)](https://zaki2993.github.io/fpl-forecast/)
[![GitHub stars](https://img.shields.io/github/stars/zaki2993/fpl-forecast?style=flat)](https://github.com/zaki2993/fpl-forecast/stargazers)
[![Last update](https://img.shields.io/github/last-commit/zaki2993/fpl-forecast/master?label=last%20update)](https://github.com/zaki2993/fpl-forecast/commits/master)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

Free predicted points for each Premier League player, and the best Fantasy Premier League (FPL) squad for the next gameweek. It updates before each deadline.

**Open the site: https://zaki2993.github.io/fpl-forecast/**

[![The best team for gameweek 15 on the FPL Forecast site](docs/screenshot.png)](https://zaki2993.github.io/fpl-forecast/)

- **Place 2 of 20** in a replay of GW1-14 of 2026/27, when compared with the totals of the public models on [FPLBench](https://fplbench.com). See [Test results](#test-results-202627-gw1-14) for the limits of this test.
- **Free and open.** No account, no install, no ads. It works on a phone and on a computer.
- **Honest track record.** From GW15, the site shows the real points of each team that it published before the deadline.

If the site helps your team, please give the repository a star. It helps other FPL players find it.

## How to use it

- **Transfers.** Open "All players". The list shows the coming gameweeks, best first. Use "Max price" to find players you can afford.
- **Captain.** See "Captain picks" next to the best team.
- **Injuries.** A yellow or red tag next to a name shows that the player may miss the match. The predictions already include the injury news.
- **Wildcard or Free Hit.** The best team is a new squad of 15 with no transfer limit. Use it as an idea for a Wildcard or a Free Hit, not as a list of transfers.
- **Updates.** The site updates one time for each gameweek, in the last 24 hours before the deadline.

## What the site shows

- **Best team.** The best legal squad of 15 players for the next gameweek. It shows the 11 starters, the bench, the captain and the vice-captain. It also shows a track record: the predicted points, the real points and the FPL average of each finished gameweek.
- **All players.** The predicted points of each player for the next 5 gameweeks. You can search the list and filter it by position and price.
- **Fixtures.** The opponents and the predicted points of each club for the next 5 gameweeks.

The footer of the site shows when the predictions were made.

## How it works

1. The scripts download the data: match statistics from FotMob, FPL data, injury news and betting odds.
2. A model predicts the points of each player in each match. It combines LightGBM models and statistical models. It uses only data from before the FPL deadline. `AGENTS.md` lists the few small known limits: the kickoff times of past seasons, the times of the odds and the cup matches.
3. An optimizer picks the squad with the most predicted points. It follows the FPL rules: a budget of 100.0 million, 2 goalkeepers, 5 defenders, 5 midfielders, 3 forwards, and not more than 3 players from one club.

No model is right every week, and FPL has luck. The track record shows the real points of each team that the site published. `AGENTS.md` has the tests of the model on past seasons.

## Test results (2026/27, GW1-14)

The model did not see 2026/27 in its training. For this test, the model made its predictions again after GW14, with only the data from before each deadline. Each week it picked a new squad (as with a free hit) and got the real FPL points. This is the method of [FPLBench](https://fplbench.com), which compares the public FPL prediction models.

| Model | Points GW1-14 | Place by total (with the 19 FPLBench models) |
|---|---|---|
| Solio Analytics (FPLBench) | 965 | 1 |
| **This model (our replay)** | **947** | **2 of 20** |
| FPL Review Premium (FPLBench) | 944 | 3 |
| Fantasy Football Scout (FPLBench) | 909 | 4 |
| Official FPL predictions (FPLBench) | 786 | 20 |
| Official FPL predictions (our replay) | 734 | - |

The FPLBench totals were read on 2026-12-09. The last row is a check of our scoring, not a model. The total of this model is the mean of 6 runs with different random seeds. The runs scored 937 to 959: place 2 in 3 runs and place 3 in 3 runs.

- This model is not on the FPLBench table. FPLBench took the predictions of the other models before each deadline. We made our predictions after the gameweeks, with only the data from before each deadline. Our squad optimizer is not the same as the FPLBench optimizer (for example, the weight of the bench). Our scoring of the official FPL predictions is 52 points lower than the FPLBench scoring. Thus the places are a comparison of totals, not an exact rank.
- The replay used all match statistics that existed before each deadline. A live run gets the FotMob statistics of a match only 3 days after the match. The replay also has small limits (see `AGENTS.md`): it uses the final kickoff times (a few matches moved after the deadline), and the times of the odds are an estimate. Thus the live results can be a little lower.
- The model got more points than the official FPL predictions in 11 of 14 gameweeks: +15 points a gameweek. This gain met the rule of the test (larger than 2 standard errors). The gaps to Solio, FPL Review and Fantasy Football Scout are small, and 14 gameweeks cannot show if they are real.
- From GW15, the track record on the site shows the real result of the predictions that were published before each deadline.

`src/final_test.py` is the test. `AGENTS.md` has the rules of the test.

## The code

The code is open so that you can read how the predictions are made. You do not need it to use the site.

You cannot run the full pipeline from this repository alone:

- The old odds and cup lists come from footP, a private project of the author.
- FotMob forbids robots and bulk retrieval without its written consent (its terms, section "Data usage & scraping").
- football-data.co.uk is for private individuals, for personal betting and academic research. It allows at most 2 automated downloads a week.
- The FPL terms restrict automated extraction of data from the game.

The author runs the pipeline on his own computer before each deadline and publishes the result in `docs/`. `AGENTS.md` describes each script and the order of the steps.

To install the packages and read the options of the live run (Python 3.14, tested on Linux):

```
git clone https://github.com/zaki2993/fpl-forecast.git
cd fpl-forecast
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python src/live.py --help
```

Without the data and a trained model, `live.py` stops at once and names the missing files.

## Help and ideas

- To report a bug in the site or the code, [open an issue](https://github.com/zaki2993/fpl-forecast/issues/new).
- To ask for a feature, open an issue too. Ideas from FPL players are welcome.
- Issues with the label [good first issue](https://github.com/zaki2993/fpl-forecast/labels/good%20first%20issue) are small tasks for a first contribution. Most of them are in the site (`docs/`), so you do not need the data.

To run the site on your computer, start a local web server in `docs/`:

```
python -m http.server -d docs
```

Then open http://localhost:8000.

## Data

**Data ownership and permission.** All third-party data belongs to its providers. This project does not own that data and gives no permission or rights to use it. This project is free and non-profit. If you want to use any provider's data—especially for profit or commercial use—read that provider's terms and ask the provider for permission first.

This repository has no raw third-party data. The scripts download it to `data/` on your computer.

- FPL API (`fantasy.premierleague.com/api`): players, prices, fixtures and deadlines.
- vaastav (`github.com/vaastav/Fantasy-Premier-League`): FPL data of past seasons. It asks for a link back when you use the data on a website. The site has this link.
- FotMob (`fotmob.com`): match statistics of each player.
- football-data.co.uk: betting odds.
- fplcache (`github.com/Randdalf/fplcache`) and AIrsenal (`github.com/alan-turing-institute/AIrsenal`): injury news.
- footP (private): the old odds and cup lists.

The FotMob pages are not in this repository. Each source has its own terms. Read them before you download data. The folder `docs/` has the files of the site and the output of the model: the predictions, the best team and the track record. It also has some FPL fields that the site shows: the name, club, position, price and injury news of each player.

## License

The MIT license in `LICENSE` covers the code and the documents of this repository. It does not cover the FPL fields in `docs/` or data from other sources. Their owners keep their rights. The Barlow fonts in `docs/fonts/` use the SIL Open Font License. See `docs/fonts/OFL.txt`.

This project is not affiliated with or endorsed by the Premier League, FPL, FotMob or football-data.co.uk. The predictions are not advice.
