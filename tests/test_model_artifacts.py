"""
Checks the committed model artifacts that cfb-ats-api loads.

models/cfb_ats_model.joblib and models/feature_columns.json are what the API
reads at startup. These tests load them the same way, check they agree with
each other, and score the sample CSV. They don't measure accuracy. They catch a
retrained model that won't load with the pinned libraries, a feature list that
no longer matches the model, or a model that can't score rows.

The sample CSV predates the 7 newer features (rest_diff and the ATS streak and
season-record columns). Those columns are left empty (NaN) when scoring rather
than filled with made-up numbers, so the scoring test proves the pipeline runs
on the sample's 39 real columns, not that those 7 get sensible values. The API's
featurizer contract and smoke tests cover those 7 with computed values.
When the sample CSV is refreshed (backlog item 10), test_sample_csv_gap fails on
purpose: delete KNOWN_MISSING_FROM_SAMPLE and that test.
"""
import json
import math
from pathlib import Path

import joblib
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = REPO_ROOT / "models" / "cfb_ats_model.joblib"
COLUMNS_PATH = REPO_ROOT / "models" / "feature_columns.json"
SAMPLE_CSV = REPO_ROOT / "data" / "notebooks" / "sample" / "cfb-ats-data-sample.csv"

# cfb-ats-api's featurizer contract test pins the same count.
EXPECTED_FEATURE_COUNT = 46

# Model features the sample CSV doesn't have yet (backlog item 10).
KNOWN_MISSING_FROM_SAMPLE = {
    "rest_diff",
    "home_ats_last4",
    "away_ats_last4",
    "home_ats_season_covers",
    "home_ats_season_games",
    "away_ats_season_covers",
    "away_ats_season_games",
}


@pytest.fixture(scope="module")
def model():
    return joblib.load(MODEL_PATH)


@pytest.fixture(scope="module")
def meta():
    with open(COLUMNS_PATH) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def sample():
    return pd.read_csv(SAMPLE_CSV, index_col=0)


def test_feature_columns_file(meta):
    columns = meta["columns"]
    assert len(columns) == EXPECTED_FEATURE_COUNT
    assert len(set(columns)) == len(columns), "duplicate column names"
    assert meta["top_factors"], "the API shows top_factors with every prediction"


def test_model_matches_feature_columns(model, meta):
    # The API passes columns in feature_columns.json order, so names and order
    # have to match what the pipeline was fitted on.
    assert list(model.feature_names_in_) == meta["columns"]
    # The API looks up class 1 (home covers) in classes_.
    assert list(model.classes_) == [0, 1]


def test_sample_csv_gap(sample, meta):
    missing = set(meta["columns"]) - set(sample.columns)
    assert missing == KNOWN_MISSING_FROM_SAMPLE, (
        "The sample CSV's missing model columns changed. If it was refreshed "
        "with every feature, delete KNOWN_MISSING_FROM_SAMPLE and this test."
    )


def test_model_scores_sample_rows(model, meta, sample):
    # Missing columns come back as NaN, never as invented values.
    features = sample.reindex(columns=meta["columns"])
    assert len(features) > 0

    proba = model.predict_proba(features)

    assert proba.shape == (len(features), 2)
    for home_lose, home_cover in proba:
        assert math.isfinite(home_cover) and 0.0 <= home_cover <= 1.0
        assert math.isclose(home_lose + home_cover, 1.0)
