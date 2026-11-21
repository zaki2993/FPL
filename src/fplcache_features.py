"""Make the FPL news inputs from the saved fplcache copies (data/raw/fplcache/).

Usage:
  .venv/bin/python src/fplcache_features.py
  .venv/bin/python src/fplcache_features.py --final   2020/21 to 2026/27, to FINAL_OUTPUT (src/final_test.py only)

For each gameweek, fetch.py saved the last FPL copy before the deadline. This
script reads the copies and makes the inputs for each row of features.csv
(one player in one fixture), for 2020/21 to 2025/26. 2026/27 is the final test:
it is not made here. The output is a separate file. features.csv does not change.

The inputs (from the FPL copy at the deadline, never from after it):
  fc_chance        FPL "chance of playing next round". FPL gives no value when
                   there is no news: the script uses 100 when the status is "a".
                   Empty for the other statuses with no value.
  fc_status        a = available, d = doubt, i = injured, s = suspended,
                   u = unavailable, n = not in the squad (a category)
  fc_news_age_h    hours from the time of the news to the FPL deadline (the real one in the copy). Empty with no news.
  fc_pen_order     the penalty taker order (1 = first). 0 = not in the list.
  fc_fk_order      the same for direct free kicks
  fc_corner_order  the same for corners and indirect free kicks
  fc_ep_next       FPL's own expected points for the gameweek, for ONE match.
                   FPL gives one value for the whole gameweek. In a double
                   gameweek the value is for both matches. The model predicts one
                   match. Thus the script divides the value by the number of
                   matches of the club in the gameweek, as known at the deadline
                   (features.csv m_dgw: 2 if it is not 0, else 1; a match postponed
                   after the deadline still counts). Both rows of the player
                   get the same value. The script prints the check.
An empty input means: no copy, the player is not in the copy, or FPL has no value.
2020/21 has copies only from about GW30. A copy that is more than 3 days before
the deadline is not used (the same rule as the news in features.py).

Output:
  data/processed/fplcache_features.csv   key: season, gw, fixture, element
                                         (fc_snapshot = the time of the copy, UTC. It is not an input.)
  data/processed/fplcache_features_final.csv   (--final) the same, with 2026/27. The rows of 2020/21 to
                                         2025/26 must be the same as in fplcache_features.csv.
"""
import argparse
import glob
import json
import lzma
import os
import re
from datetime import timedelta

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw", "fplcache")
OUT = os.path.join(ROOT, "data", "processed")
OUTPUT = os.path.join(OUT, "fplcache_features.csv")
FINAL_OUTPUT = os.path.join(OUT, "fplcache_features_final.csv")

SEASONS = ["2020-21", "2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]  # not 2026/27
FINAL_SEASONS = [*SEASONS, "2026-27"]  # --final only
DEADLINE = timedelta(minutes=90)  # the deadline is 90 minutes before the first kickoff (as in features.py)
MAX_AGE = timedelta(days=3)  # a copy that is older than 3 days at the deadline is not used
STATUS = ["a", "d", "i", "s", "u", "n"]
ORDERS = {"fc_pen_order": "penalties_order", "fc_fk_order": "direct_freekicks_order",
          "fc_corner_order": "corners_and_indirect_freekicks_order"}
FILE = re.compile(r"GW(\d+)_(\d{8}_\d{4})\.json\.xz$")
KEY = ["season", "gw", "fixture", "element"]


def deadlines_and_matches():
    """The deadline of each gameweek, and the number of matches of each club in each gameweek."""
    m = pd.read_csv(os.path.join(OUT, "match_ids.csv"))
    m = m[m["season"].isin(SEASONS) & m["kickoff"].notna()].copy()
    m["kickoff"] = pd.to_datetime(m["kickoff"], utc=True)
    first = m.groupby(["season", "gw"])["kickoff"].min() - DEADLINE
    deadline = first.rename("deadline").reset_index()
    teams = pd.concat([m[["season", "gw", "home"]].rename(columns={"home": "team"}),
                       m[["season", "gw", "away"]].rename(columns={"away": "team"})])
    matches = teams.groupby(["season", "gw", "team"]).size().rename("matches").reset_index()
    return deadline, matches


def read_copies(deadline):
    """One table with all the players of all the copies (one copy for each gameweek)."""
    rows, times = [], []
    for season, gw, deadline_time in deadline[["season", "gw", "deadline"]].itertuples(index=False):
        files = glob.glob(os.path.join(RAW, season, f"GW{int(gw):02d}_*.json.xz"))
        if not files:
            continue
        m = FILE.search(files[0])
        taken = pd.to_datetime(m.group(2), format="%Y%m%d_%H%M", utc=True)
        if taken >= deadline_time:
            raise ValueError(f"{season} GW{gw}: the copy {taken} is not before the deadline {deadline_time}")
        with lzma.open(files[0]) as f:
            data = json.load(f)
        next_gw = [e["id"] for e in data["events"] if e.get("is_next")]
        if next_gw != [int(gw)]:
            raise ValueError(f"{season} GW{gw}: the copy shows the next gameweek {next_gw}")
        real = [pd.to_datetime(e["deadline_time"], utc=True) for e in data["events"] if e["id"] == int(gw)]
        if len(real) != 1 or taken >= real[0]:
            raise ValueError(f"{season} GW{gw}: the copy {taken} is not before the FPL deadline {real}")
        news = [e["news_added"] for e in data["elements"] if e.get("news_added")]
        latest = pd.to_datetime(max(news), utc=True) if news else None
        times.append({"season": season, "gw": int(gw), "taken": taken, "deadline": deadline_time,
                      "real_deadline": real[0], "last_news": latest})
        for e in data["elements"]:
            row = {"season": season, "gw": int(gw), "code": int(e["code"]), "status": e.get("status"),
                   "chance": e.get("chance_of_playing_next_round"), "news_added": e.get("news_added"),
                   "ep_next": e.get("ep_next")}
            for name, key in ORDERS.items():
                # An empty order in a copy with the field means "not in the list" (0).
                row[name] = np.nan if key not in e else (e[key] or 0)
            rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(times)


def use_final():
    """Include 2026/27 and write FINAL_OUTPUT (the final test only). fplcache_features.csv does not change."""
    global SEASONS, OUTPUT
    SEASONS, OUTPUT = FINAL_SEASONS, FINAL_OUTPUT


def main():
    parser = argparse.ArgumentParser(description="Make the FPL news inputs from the fplcache copies.")
    parser.add_argument("--final", action="store_true", help="include 2026/27 (the final test only)")
    if parser.parse_args().final:
        use_final()
    deadline, matches = deadlines_and_matches()
    copies, times = read_copies(deadline)
    if copies.empty:
        raise SystemExit("no copies in data/raw/fplcache/: run fetch.py --fplcache")

    # Check: the time of each copy against the deadline and against its newest news.
    times["gap_h"] = (times["real_deadline"] - times["taken"]).dt.total_seconds() / 3600
    moved = (times["real_deadline"] - times["deadline"]).abs() > timedelta(minutes=1)
    print(f"Gameweeks where the deadline from the kickoffs is not the FPL deadline (more than 1 minute): "
          f"{int(moved.sum())} of {len(times)}")
    for r in times[moved].itertuples():
        print(f"  {r.season} GW{r.gw}: kickoffs {r.deadline:%Y-%m-%d %H:%M}, FPL {r.real_deadline:%Y-%m-%d %H:%M}")
    after = (times["last_news"] > times["taken"] + timedelta(minutes=1)).sum()
    old = times["gap_h"] > MAX_AGE.total_seconds() / 3600
    print(f"Copies: {len(times)}. All are before the deadline. Hours before the deadline: "
          f"min {times['gap_h'].min():.1f}, median {times['gap_h'].median():.1f}, max {times['gap_h'].max():.1f}.")
    print(f"Copies with news that is newer than the copy: {after} (should be 0). "
          f"Copies more than 3 days old: {int(old.sum())} (not used).")
    copies = copies.merge(times[["season", "gw", "taken", "real_deadline", "gap_h"]], on=["season", "gw"])
    copies = copies[copies["gap_h"] <= MAX_AGE.total_seconds() / 3600]

    # The rows: the same rows as features.csv (players.csv has the club of the player).
    key = pd.read_csv(os.path.join(OUT, "features.csv"), usecols=[*KEY, "code", "news_chance", "m_dgw"])
    key = key[key["season"].isin(SEASONS)]
    club = pd.read_csv(os.path.join(OUT, "players.csv"), usecols=[*KEY, "team"])
    rows = key.merge(club, on=KEY, how="left", validate="one_to_one")
    if rows["team"].isna().any() or rows["m_dgw"].isna().any():
        raise ValueError("some rows have no club or no match count")
    # The matches of the club in the gameweek, as known at the deadline (not the final list).
    final = rows.merge(matches, on=["season", "gw", "team"], how="left", validate="many_to_one")["matches"]
    rows["matches"] = np.where(rows["m_dgw"] > 0, 2, 1)
    print(f"Rows where the match count at the deadline is not the final one: {int((final != rows['matches']).sum())}")
    rows = rows.merge(copies, on=["season", "gw", "code"], how="left", validate="many_to_one")

    # The inputs.
    out = rows[KEY].copy()
    out["fc_snapshot"] = rows["taken"].dt.strftime("%Y-%m-%d %H:%M")
    out["fc_chance"] = np.where(rows["chance"].notna(), rows["chance"],
                                np.where(rows["status"] == "a", 100.0, np.nan))
    out["fc_status"] = pd.Categorical(rows["status"], categories=STATUS)
    news_time = pd.to_datetime(rows["news_added"], utc=True)
    out["fc_news_age_h"] = (rows["real_deadline"] - news_time).dt.total_seconds() / 3600
    for name in ORDERS:
        out[name] = rows[name]
    out["fc_ep_next"] = pd.to_numeric(rows["ep_next"]) / rows["matches"]
    out.loc[rows["taken"].isna(), "fc_snapshot"] = np.nan

    # Check: ep_next of a double gameweek is for both matches. The raw value of a
    # player of a club with 2 matches should be about 2 times the value of a club with 1 match.
    raw = rows.assign(ep=pd.to_numeric(rows["ep_next"])).drop_duplicates(["season", "gw", "code"])
    raw = raw[raw["ep"] > 0]
    mean_ep = raw.groupby(raw["matches"] > 1)["ep"].mean()
    if True in mean_ep.index:
        print(f"ep_next check: mean raw value, club with 1 match {mean_ep[False]:.2f}, "
              f"club with 2 matches {mean_ep[True]:.2f} (ratio {mean_ep[True] / mean_ep[False]:.2f})")
    out.to_csv(OUTPUT, index=False)
    print(f"Saved {OUTPUT} ({len(out)} rows)")
    if OUTPUT == FINAL_OUTPUT:
        # The old seasons must be the same as in the normal file (2026/27 changes nothing before it).
        normal = os.path.join(OUT, "fplcache_features.csv")
        final = pd.read_csv(OUTPUT, low_memory=False)
        final = final[final["season"] != "2026-27"].reset_index(drop=True)
        pd.testing.assert_frame_equal(final, pd.read_csv(normal, low_memory=False))
        print(f"The 2020/21-2025/26 rows are the same as in {normal}")

    # The coverage of each season.
    print("\nCoverage (the share of the rows of the season with a value):")
    cols = ["fc_chance", "fc_status", "fc_news_age_h", "fc_pen_order", "fc_fk_order", "fc_corner_order", "fc_ep_next"]
    table = out.groupby("season")[cols].agg(lambda s: s.notna().mean())
    table.insert(0, "rows", out.groupby("season").size())
    table.insert(1, "gameweeks", out.dropna(subset=["fc_snapshot"]).groupby("season")["gw"].nunique())
    print(table.round(3).to_string())
    print("\nStatus of the rows (share):")
    print(pd.crosstab(out["season"], out["fc_status"], normalize="index").round(3).to_string())

    # Check: fc_chance against the news of AIrsenal (features.csv news_chance, 2025/26 GW4+).
    both = pd.DataFrame({"news": rows["news_chance"], "fc": out["fc_chance"]})[rows["news_chance"].notna()]
    same = (both["news"] == both["fc"]).mean()
    print(f"\n2025-26: {len(both)} rows have news_chance. fc_chance is the same on {same:.1%}, "
          f"fc_chance is empty on {both['fc'].isna().mean():.1%}.")
    diff = both[both["news"] != both["fc"]].fillna(-1).value_counts().head(8)
    print("The most common differences (news_chance, fc_chance, rows; -1 = empty):")
    print(diff.to_string())


if __name__ == "__main__":
    main()
