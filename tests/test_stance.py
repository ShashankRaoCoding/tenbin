import json
import shutil

import pytest

from tenbin import Stance, files


def test_three_answers_in_one_batch(stance):
    pairs = [("yes", "a"), ("a much longer sentence here", "no"), ("a", "b")]
    assert [v.answer for v in stance.judge(pairs)] == ["supports", "contradicts", "neutral"]


def test_scores_add_up_to_one(stance):
    [v] = stance.judge([("yes no yes", "a")])
    assert sum(v.scores.values()) == pytest.approx(1)


def test_a_pair_scores_the_same_alone_and_in_a_batch(stance):
    pair = ("yes", "a")
    alone = stance.judge([pair])[0]
    batched = stance.judge([pair, ("a " * 50, "b")])[0]
    assert alone.scores == pytest.approx(batched.scores)


def test_very_long_text_is_cut(stance):
    assert len(stance.judge([("a " * 5000, "b")])) == 1


def test_no_pairs(stance):
    assert stance.judge([]) == []


def test_order_of_answers_comes_from_the_model(model_folder, tmp_path):
    shutil.copytree(model_folder, tmp_path / "m")
    swapped = {"0": "ENTAILMENT", "1": "CONTRADICTION", "2": "NEUTRAL"}
    (tmp_path / "m" / "config.json").write_text(json.dumps({"id2label": swapped}))
    [v] = Stance(files.in_folder(tmp_path / "m")).judge([("yes", "a")])
    assert v.answer == "contradicts"


@pytest.mark.parametrize("machine, want", [
    ("x86_64", "avx2"), ("AMD64", "avx2"), ("arm64", "arm64"), ("aarch64", "arm64"),
])
def test_network_suits_the_processor(machine, want):
    assert want in files.network_name(machine)
