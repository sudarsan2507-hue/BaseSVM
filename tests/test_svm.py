"""Tests for the from-scratch linear SVM."""
import os

import pytest

from train_svm import load_csv, predict, train_linear_svm

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def test_predict_uses_the_sign_of_the_decision():
    assert predict(1.0, -4.0, 5.0) == 1
    assert predict(1.0, -4.0, 3.0) == -1
    assert predict(1.0, -4.0, 4.0) == 1   # on the boundary counts as positive


def test_separates_a_simple_dataset():
    xs = [1, 2, 3, 6, 7, 8]
    ys = [-1, -1, -1, 1, 1, 1]
    w, b = train_linear_svm(xs, ys, epochs=500)
    assert w > 0
    assert [predict(w, b, x) for x in xs] == ys
    boundary = -b / w
    assert 3 < boundary < 6


def test_flipped_labels_flip_the_weight():
    xs = [1, 2, 3, 6, 7, 8]
    ys = [1, 1, 1, -1, -1, -1]
    w, _ = train_linear_svm(xs, ys, epochs=500)
    assert w < 0


def test_stronger_regularisation_gives_a_smaller_weight():
    xs = [1, 2, 3, 6, 7, 8]
    ys = [-1, -1, -1, 1, 1, 1]
    w_low, _ = train_linear_svm(xs, ys, reg=0.001, epochs=500)
    w_high, _ = train_linear_svm(xs, ys, reg=0.5, epochs=500)
    assert abs(w_high) < abs(w_low)


def test_training_is_deterministic():
    xs = [0.5, 1.5, 4.0, 5.5]
    ys = [-1, -1, 1, 1]
    assert train_linear_svm(xs, ys, epochs=200) == train_linear_svm(xs, ys, epochs=200)


def test_load_csv(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("x,y\n1.5,-1\n6,1\n")
    assert load_csv(str(p)) == ([1.5, 6.0], [-1, 1])


@pytest.mark.skipif(not os.path.exists(os.path.join(DATA, "svm_hours_train.csv")), reason="sample data not in repo")
def test_bundled_data_trains_well():
    xs, ys = load_csv(os.path.join(DATA, "svm_hours_train.csv"))
    tx, ty = load_csv(os.path.join(DATA, "svm_hours_test.csv"))
    w, b = train_linear_svm(xs, ys)
    acc = sum(predict(w, b, x) == y for x, y in zip(tx, ty)) / len(ty)
    assert acc >= 0.8
    # the README reports a pass/fail boundary around 4.4 hours of study
    assert 3.5 < -b / w < 5.5
