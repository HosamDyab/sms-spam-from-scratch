import math

import pytest

from spam_nb.cli import main
from spam_nb.data import folds, load
from spam_nb.evaluate import cross_validate
from spam_nb.model import NaiveBayes, tokenize

SAMPLES = [("spam", f"WIN £{n}00 cash now! call 0900{n}1234") for n in range(1, 11)] + [
    ("ham", f"see you at lunch, table {n}") for n in range(1, 31)]


def test_values_are_generalised():
    words = tokenize("Win £1,000 at www.example.com or call 09061234567")
    assert {"_money_", "_url_", "_number_"} <= set(words)


def test_probability_matches_a_hand_calculation():
    model = NaiveBayes(alpha=1).fit([("spam", "free"), ("ham", "lunch")])
    # P(free|spam) = 2/3, P(free|ham) = 1/3, equal priors
    assert model.spam_probability("free") == pytest.approx(2 / 3)
    assert model.token_weight("free") == pytest.approx(math.log(2))


def test_unknown_words_fall_back_to_the_prior():
    model = NaiveBayes().fit([("spam", "free")] + [("ham", "lunch")] * 3)
    assert model.spam_probability("zzz") == pytest.approx(0.25)


def test_separates_the_classes():
    model = NaiveBayes().fit(SAMPLES)
    assert model.spam_probability("WIN cash now! call 09001112223") > 0.99
    assert model.spam_probability("lunch at the table?") < 0.01
    assert model.explain("win cash")[0][1] > 0


def test_very_long_message_does_not_overflow():
    assert NaiveBayes().fit(SAMPLES).spam_probability("win cash " * 5000) == pytest.approx(1)


def test_folds_are_disjoint_and_stratified():
    for train, test in folds(SAMPLES):
        assert not set(train) & set(test) and len(test) == 8
        assert sum(label == "spam" for label, _ in test) == 2


def test_both_classes_are_required():
    with pytest.raises(ValueError):
        NaiveBayes().fit([("ham", "hi")])


def test_cross_validation():
    assert cross_validate(SAMPLES)["f1"] == 1


def test_cli_and_model_roundtrip(tmp_path, capsys):
    data, model = tmp_path / "sms.tsv", tmp_path / "model.json"
    data.write_text("\n".join("\t".join(s) for s in SAMPLES + SAMPLES[:3]), encoding="utf-8")
    assert len(load(data)) == len(SAMPLES)
    options = ["--data", str(data), "--model", str(model)]
    assert main([*options, "check", "hi"]) == 2
    assert main([*options, "train"]) == 0
    assert main([*options, "check", "WIN cash now! call 09001112223"]) == 1
    assert main([*options, "check", "see you at lunch"]) == 0
