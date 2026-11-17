"""Test the FPL news inputs of fplcache (data/processed/fplcache_features.csv) with evaluate.py.

Usage:
  .venv/bin/python src/test_fplcache.py T1            availability inputs, x the news after the model
  .venv/bin/python src/test_fplcache.py T1-nonews     the same inputs, no news multiplication
  .venv/bin/python src/test_fplcache.py T2            T1 + the set-piece takers
  .venv/bin/python src/test_fplcache.py T3            T2 + ep_next
  add --groups 0  to run only the seed group 0 (a quick run, not a final result)

Each candidate adds the inputs to the baseline inputs and trains the same blend as the
baseline (evaluate.blend). The keep rule is fixed before the tests (evaluate.py):
the main score is top20, the minimum gain is 0.05. Captain, top5 and sq_err are guards.
features.csv does not change, so the saved baseline stays the same.

T1-nonews: evaluate.gw_scores does not multiply the candidate by the news, because
the model has the news as an input. The baseline is always multiplied.
Each test takes about 1 hour with 3 seed groups.
"""
import argparse
import os

import numpy as np
import pandas as pd

import evaluate
import model

FC = os.path.join(model.ROOT, "data", "processed", "fplcache_features.csv")
KEY = ["season", "gw", "fixture", "element"]
STATUS = ["a", "d", "i", "s", "u", "n"]
AVAILABILITY = ["fc_chance", "fc_status", "fc_news_age_h"]
SET_PIECES = ["fc_pen_order", "fc_fk_order", "fc_corner_order"]
TESTS = {
    "T1": (AVAILABILITY, True),
    "T1-nonews": (AVAILABILITY, False),
    "T2": (AVAILABILITY + SET_PIECES, True),
    "T3": (AVAILABILITY + SET_PIECES + ["fc_ep_next"], True),
}


def load_fc(cols):
    fc = pd.read_csv(FC, usecols=[*KEY, *cols])
    if "fc_status" in cols:
        fc["fc_status"] = pd.Categorical(fc["fc_status"], categories=STATUS)
    return fc


def add_inputs(rows, fc):
    """Add the inputs to rows. The rows keep their order (the baseline prediction has the same order)."""
    out = rows.merge(fc, on=KEY, how="left", validate="one_to_one")
    if not (np.array_equal(out["fixture"], rows["fixture"]) and np.array_equal(out["element"], rows["element"])):
        raise ValueError("the merge changed the order of the rows")
    return out


def make_candidate(cols):
    fc = load_fc(cols)

    def candidate(data, train, rows, columns, seeds, base, history):
        return evaluate.blend(add_inputs(data, fc), train, add_inputs(rows, fc), [*columns, *cols], seeds)

    return candidate


def main():
    parser = argparse.ArgumentParser(description="Test the fplcache inputs.")
    parser.add_argument("test", choices=list(TESTS))
    parser.add_argument("--groups", default="0,1,2", help="the seed groups, for example 0 or 0,1,2")
    args = parser.parse_args()
    cols, news_after = TESTS[args.test]
    groups = tuple(int(g) for g in args.groups.split(","))
    print(f"{args.test}: inputs {cols}. News multiplication: {'yes' if news_after else 'no'}.", flush=True)
    evaluate.evaluate(f"fplcache_{args.test}", make_candidate(cols), "top20", groups=groups, news_after=news_after)


if __name__ == "__main__":
    main()
