"""Checks on made-up data. No patient data is needed and no result is reported."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import oncoxai_xai as ox


@pytest.fixture(scope="module")
def cohort():
    """Synthetic patients whose risk rises with the second diameter."""
    rng = np.random.default_rng(1)
    n = 150
    ld1 = rng.integers(20, 150, n)
    ld2 = np.clip(ld1 + rng.integers(-40, 20, n), 0, None)
    table = pd.DataFrame({"age": rng.uniform(28, 68, n).round(2), "HR Pos": rng.integers(0, 2, n),
                          "Her2MostPos": rng.integers(0, 2, n), ox.LD1: ld1, ox.LD2: ld2})
    event = rng.exponential(4000 * np.exp(-0.03 * (ld2 - 60)))
    censor = rng.uniform(500, 2500, n)
    table["RFS"] = np.ceil(np.minimum(event, censor)) + 50
    table["rfs_ind"] = (event <= censor).astype(int)
    return ox.day42_cohort(table)


@pytest.fixture(scope="module", params=["cox", "prototype"])
def model(request, cohort):
    made = ox.CoxModel(ox.SET_C) if request.param == "cox" else ox.PrototypeCox(ox.SET_C)
    return made.fit(cohort)


def test_risk_matches_lifelines(cohort):
    model = ox.CoxModel(ox.SET_C).fit(cohort)
    expected = 1 - model.cox.predict_survival_function(cohort[ox.SET_C], times=[ox.HORIZON]).iloc[0]
    assert np.allclose(model.risk(cohort), expected)


def test_contributions_add_up(model, cohort):
    assert np.allclose(model.contributions(cohort).sum(axis=1), model.log_risk(cohort))


def test_k_medoids_finds_obvious_groups():
    x = np.array([0, 1, 2, 50, 51, 52, 100, 101, 102.0])
    assert sorted(ox.k_medoids(np.abs(x[:, None] - x[None]), 3)) == [1, 4, 7]


def test_prototypes_are_real_patients_with_valid_weights(cohort):
    model = ox.PrototypeCox(ox.SET_C, k=5).fit(cohort)
    merged = model.prototypes[ox.GENES].merge(cohort[ox.GENES].drop_duplicates())
    assert len(merged) == 5
    weights = model.similarity(cohort).to_numpy()
    assert (weights >= 0).all() and np.allclose(weights.sum(axis=1), 1)
    # A prototype resembles itself more than any other prototype.
    assert (model.similarity(model.prototypes).to_numpy().argmax(axis=1) == np.arange(5)).all()
    table = model.prototype_table(cohort)
    assert table.patients.sum() == len(cohort) and table.events.sum() == cohort.rfs_ind.sum()


def test_prototypes_ignore_outcomes(cohort):
    shuffled = cohort.copy()
    order = np.random.default_rng(0).permutation(len(cohort))
    shuffled[["time", "rfs_ind"]] = cohort[["time", "rfs_ind"]].to_numpy()[order]
    a, b = [ox.PrototypeCox(ox.SET_C).fit(f).prototypes[ox.GENES] for f in (cohort, shuffled)]
    pd.testing.assert_frame_equal(a, b)


def test_counterfactual_respects_the_rules(model, cohort):
    risk = model.risk(cohort)
    target = np.median(risk)
    search = ox.CounterfactualSearch(model, cohort)
    for i in np.argsort(-risk)[:4]:
        patient = cohort.iloc[i]
        found = search.run(patient, target)
        new = found["patient"]
        assert found["reached"] == (found["risk"] <= target)
        assert (new[ox.CLINICAL] == patient[ox.CLINICAL]).all()
        assert new[ox.LD2] >= 0
        assert set(found["changed"]) <= {ox.LD1, ox.LD2}


def test_search_is_close_to_the_exhaustive_answer(model, cohort):
    risk = model.risk(cohort)
    target = np.median(risk)
    search = ox.CounterfactualSearch(model, cohort)
    for i in np.argsort(-risk)[:4]:
        patient = cohort.iloc[i]
        exact, found = search.exhaustive(patient, target), search.run(patient, target)
        assert found["reached"] == exact["reached"]
        assert found["cost"] >= exact["cost"] - 1e-9
        assert found["cost"] <= exact["cost"] + 0.03


def test_low_risk_patient_needs_no_change(model, cohort):
    patient = cohort.iloc[model.risk(cohort).argmin()]
    found = ox.CounterfactualSearch(model, cohort).run(patient, target=0.99)
    assert found["changed"] == [] and found["cost"] == 0


def test_cross_validation_scores(cohort):
    scores = ox.cross_validate(cohort, {"Reference": None, "Prototype": lambda: ox.PrototypeCox(ox.SET_C)}, 1)
    assert len(scores) == 10 and scores.C.between(0, 1).all() and scores.Brier.between(0, 1).all()
