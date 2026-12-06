"""Tests for the evaluation helpers in workflow.py (written in the Lab03 pytest style)."""
import io
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
import pytest

from workflow import (FRESH, LOG_FILE, QUEUES, SAMPLE, confusion_counts, evaluate_fresh, normalize, prepare,
                      team_metrics, train)

CLEAN, COUNTS = prepare(SAMPLE)
MODEL, RESULTS, SCORES = train(CLEAN)

# A tiny example small enough to check by hand.
SMALL = pd.DataFrame({
    "intent": ["track_order", "track_order", "get_refund", "get_refund"],
    "prediction": ["track_order", "get_refund", "get_refund", "get_refund"],
})


def test_confusion_counts_sum_to_number_of_rows():
    assert confusion_counts(SMALL).values.sum() == len(SMALL)
    assert confusion_counts(RESULTS).values.sum() == len(RESULTS)


def test_confusion_diagonal_is_the_correct_predictions():
    table = confusion_counts(RESULTS)
    diagonal = sum(table.iloc[i, i] for i in range(len(table)))
    assert diagonal == (RESULTS["intent"] == RESULTS["prediction"]).sum()


def test_confusion_small_example():
    table = confusion_counts(SMALL)
    assert table.loc["Order tracking", "Order tracking"] == 1
    assert table.loc["Order tracking", "Refund requests"] == 1
    assert table.loc["Refund requests", "Refund requests"] == 2


def test_metrics_small_example():
    metrics = team_metrics(SMALL)
    order = metrics[metrics["Team"] == "Order tracking"].iloc[0]
    refund = metrics[metrics["Team"] == "Refund requests"].iloc[0]
    assert order["Precision"] == 1.0
    assert order["Recall"] == 0.5
    assert round(refund["Precision"], 3) == 0.667
    assert refund["Recall"] == 1.0
    assert round(refund["F1"], 3) == 0.8


def test_metrics_are_between_0_and_1():
    for results in [SMALL, RESULTS]:
        metrics = team_metrics(results)
        for column in ["Precision", "Recall", "F1"]:
            assert ((metrics[column] >= 0) & (metrics[column] <= 1)).all()


def test_perfect_predictions_give_1():
    perfect = pd.DataFrame({"intent": list(QUEUES), "prediction": list(QUEUES)})
    metrics = team_metrics(perfect)
    assert (metrics[["Precision", "Recall", "F1"]] == 1.0).all().all()


def test_macro_average_is_the_mean_of_the_teams():
    metrics = team_metrics(RESULTS)
    teams = metrics[metrics["Team"] != "Macro average"]
    macro = metrics[metrics["Team"] == "Macro average"].iloc[0]
    assert len(teams) == len(QUEUES)
    assert round(macro["F1"], 6) == round(teams["F1"].mean(), 6)


def test_fresh_csv_has_at_least_10_messages_per_intent():
    fresh = pd.read_csv(FRESH)
    assert list(fresh.columns) == ["message", "intent"]
    assert set(fresh["intent"]) == set(QUEUES)
    counts = fresh["intent"].value_counts()
    for intent in QUEUES:
        assert counts[intent] >= 10      # the team can add more messages


def test_fresh_messages_are_not_in_the_training_data():
    training_texts = set(normalize(text) for text in pd.read_csv(SAMPLE)["instruction"])
    for message in pd.read_csv(FRESH)["message"]:
        assert normalize(message) not in training_texts


def test_evaluate_fresh_returns_sensible_results():
    accuracy, mistakes, table, metrics = evaluate_fresh(MODEL)
    assert 0 <= accuracy <= 1          # an honest test: no minimum score is required
    total = len(pd.read_csv(FRESH))
    assert table.values.sum() == total
    assert len(mistakes) == round((1 - accuracy) * total)
    assert (mistakes["intent"] != mistakes["prediction"]).all()


def test_evaluate_fresh_rejects_a_bad_file():
    with pytest.raises(ValueError):
        evaluate_fresh(MODEL, io.StringIO("text,label\nhello,get_refund"))


def test_evaluate_fresh_rejects_an_unknown_intent():
    with pytest.raises(ValueError):
        evaluate_fresh(MODEL, io.StringIO("message,intent\nrefund please,refund"))


def test_evaluate_fresh_rejects_a_blank_message():
    with pytest.raises(ValueError):
        evaluate_fresh(MODEL, io.StringIO("message,intent\n!!!,get_refund"))


def test_log_file_gets_written():
    before = LOG_FILE.read_text(encoding="utf-8").count("Loaded") if LOG_FILE.exists() else 0
    prepare(SAMPLE)
    after = LOG_FILE.read_text(encoding="utf-8").count("Loaded")
    assert after == before + 1        # a new INFO line, not one left from an earlier run
