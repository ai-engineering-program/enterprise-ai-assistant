from __future__ import annotations

import json
import math
import random

import pytest

from app.hitl.confidence import (
    DEFAULT_LEVELS,
    DEFAULT_MODEL,
    LEVEL_HIGH,
    LEVEL_LOW,
    LEVEL_MEDIUM,
    REASON_OK,
    REASON_TOO_FEW,
    REASON_UNREACHABLE,
    STATUS_INSUFFICIENT,
    STATUS_OK,
    STATUS_RECALIBRATE,
    CalibrationReport,
    ConfidenceLevels,
    ConfidenceModel,
    ConfidenceScorer,
    CurvePoint,
    IsotonicCalibrator,
    automation_curve,
    brier_score,
    calibration_report,
    calibration_status,
    choose_threshold,
    expected_calibration_error,
    fit_logistic,
    missing_signals,
    pav,
    reliability_bins,
    sigmoid,
)
from app.hitl.uncertainty import (
    SIGNAL_AMBIGUITY,
    SIGNAL_NAMES,
    SIGNAL_OUT_OF_DOMAIN,
    SIGNAL_RETRIEVAL_GAP,
    SIGNAL_RETRIEVAL_QUALITY,
    SIGNAL_SELF_CONSISTENCY,
    SIGNAL_SOURCE_CONFLICT,
    UncertaintyProfile,
    UncertaintySignal,
    unavailable,
)
from app.routing.shadow import wilson_lower_bound


# ---------- вспомогательные объекты: только числа, без сети и без моделей ----------


def make_profile(values: dict[str, float] | None = None, missing: tuple[str, ...] = ()) -> UncertaintyProfile:
    values = values or {}
    signals = []
    for name in SIGNAL_NAMES:
        if name in missing:
            signals.append(unavailable(name, "test"))
        else:
            signals.append(UncertaintySignal(name, values.get(name, 0.0)))
    return UncertaintyProfile("q", tuple(signals))


def _clip(x: float) -> float:
    return min(1.0, max(0.0, x))


def make_dataset(n: int, seed: int) -> tuple[list[UncertaintyProfile], list[bool]]:
    """Синтетические обращения: скрытая «трудность» d задаёт и сигналы, и вероятность верного ответа."""
    rng = random.Random(seed)
    profiles: list[UncertaintyProfile] = []
    outcomes: list[bool] = []
    for _ in range(n):
        d = rng.random()

        def sig(name, base, slope, noise=0.05, avail=1.0):
            if rng.random() > avail:
                return unavailable(name, "test")
            return UncertaintySignal(name, _clip(base + slope * d + rng.gauss(0, noise)))

        signals = (
            sig(SIGNAL_RETRIEVAL_QUALITY, 0.10, 0.35),
            sig(SIGNAL_RETRIEVAL_GAP, 0.30, 0.10, 0.25),
            sig(SIGNAL_SOURCE_CONFLICT, 0.0, 0.15, 0.10),
            sig(SIGNAL_SELF_CONSISTENCY, 0.05, 0.45, 0.10, avail=0.85),
            sig(SIGNAL_OUT_OF_DOMAIN, 0.15, 0.05, 0.10),
            sig(SIGNAL_AMBIGUITY, 0.10, 0.10, 0.15),
        )
        profiles.append(UncertaintyProfile("q", signals))
        outcomes.append(rng.random() < _clip(0.98 - 0.80 * d**1.6))
    return profiles, outcomes


# Пример из текста урока: 10 ответов, оценка уверенности и итог проверки оператором.
TEN_SCORES = [0.95, 0.92, 0.91, 0.90, 0.88, 0.85, 0.70, 0.65, 0.40, 0.30]
TEN_CORRECT = [True, True, False, True, False, False, True, False, False, False]


# ======================================================================
# Задание 1: confidence scorer, метрики калибровки
# ======================================================================


@pytest.mark.unit
class TestConfidenceModel:
    def test_zero_uncertainty_gives_sigmoid_of_bias(self):
        model = ConfidenceModel({SIGNAL_RETRIEVAL_QUALITY: 2.0}, bias=1.5)
        assert model.raw_score(make_profile()) == pytest.approx(sigmoid(1.5))

    def test_exact_value(self):
        model = ConfidenceModel({SIGNAL_RETRIEVAL_QUALITY: 2.0}, bias=1.0)
        profile = make_profile({SIGNAL_RETRIEVAL_QUALITY: 0.5})
        assert model.raw_score(profile) == pytest.approx(0.5)

    def test_more_uncertainty_means_lower_confidence(self):
        low = make_profile({SIGNAL_RETRIEVAL_QUALITY: 0.1, SIGNAL_SELF_CONSISTENCY: 0.1})
        high = make_profile({SIGNAL_RETRIEVAL_QUALITY: 0.6, SIGNAL_SELF_CONSISTENCY: 0.5})
        assert DEFAULT_MODEL.raw_score(low) > DEFAULT_MODEL.raw_score(high)

    def test_features_follow_signal_names_order(self):
        values = {name: round(0.1 * (i + 1), 1) for i, name in enumerate(SIGNAL_NAMES)}
        model = ConfidenceModel({})
        assert model.features(make_profile(values)) == tuple(values[n] for n in SIGNAL_NAMES)

    def test_unavailable_signal_is_imputed(self):
        model = ConfidenceModel({}, missing_value=0.4)
        profile = make_profile({SIGNAL_AMBIGUITY: 0.2}, missing=(SIGNAL_SELF_CONSISTENCY,))
        features = model.features(profile)
        assert features[SIGNAL_NAMES.index(SIGNAL_SELF_CONSISTENCY)] == 0.4
        assert features[SIGNAL_NAMES.index(SIGNAL_AMBIGUITY)] == 0.2

    def test_absent_signal_is_imputed(self):
        model = ConfidenceModel({}, missing_value=0.5)
        profile = UncertaintyProfile("q", (UncertaintySignal(SIGNAL_RETRIEVAL_QUALITY, 0.1),))
        features = model.features(profile)
        assert features[0] == 0.1
        assert features[1:] == (0.5,) * (len(SIGNAL_NAMES) - 1)

    def test_missing_signal_lowers_confidence(self):
        full = make_profile({n: 0.05 for n in SIGNAL_NAMES})
        partial = make_profile({n: 0.05 for n in SIGNAL_NAMES}, missing=(SIGNAL_SELF_CONSISTENCY,))
        assert DEFAULT_MODEL.raw_score(partial) < DEFAULT_MODEL.raw_score(full)

    def test_validation(self):
        with pytest.raises(ValueError):
            ConfidenceModel({"unknown_signal": 1.0})
        with pytest.raises(ValueError):
            ConfidenceModel({SIGNAL_AMBIGUITY: float("nan")})
        with pytest.raises(ValueError):
            ConfidenceModel({}, bias=float("inf"))
        with pytest.raises(ValueError):
            ConfidenceModel({}, missing_value=1.5)

    def test_weights_are_copied(self):
        weights = {SIGNAL_AMBIGUITY: 1.0}
        model = ConfidenceModel(weights)
        weights[SIGNAL_AMBIGUITY] = 99.0
        assert model.weights[SIGNAL_AMBIGUITY] == 1.0
        with pytest.raises(TypeError):
            model.weights[SIGNAL_AMBIGUITY] = 5.0  # type: ignore[index]


@pytest.mark.unit
class TestMissingSignals:
    def test_lists_unavailable_in_order(self):
        profile = make_profile(missing=(SIGNAL_AMBIGUITY, SIGNAL_RETRIEVAL_GAP))
        assert missing_signals(profile) == (SIGNAL_RETRIEVAL_GAP, SIGNAL_AMBIGUITY)

    def test_absent_counts_as_missing(self):
        profile = UncertaintyProfile("q", (UncertaintySignal(SIGNAL_RETRIEVAL_QUALITY, 0.1),))
        assert missing_signals(profile) == SIGNAL_NAMES[1:]

    def test_complete_profile(self):
        assert missing_signals(make_profile()) == ()


@pytest.mark.unit
class TestFitLogistic:
    def _informative_data(self, n: int = 400):
        """Информативен только self_consistency; остальные сигналы — шум."""
        rng = random.Random(7)
        profiles, correct = [], []
        for _ in range(n):
            u = rng.random()
            values = {name: rng.random() for name in SIGNAL_NAMES}
            values[SIGNAL_SELF_CONSISTENCY] = u
            profiles.append(make_profile(values))
            correct.append(u < 0.5)
        return profiles, correct

    def test_learns_informative_signal(self):
        profiles, correct = self._informative_data()
        model = fit_logistic(profiles, correct)
        w_sc = model.weights[SIGNAL_SELF_CONSISTENCY]
        others = [abs(w) for name, w in model.weights.items() if name != SIGNAL_SELF_CONSISTENCY]
        assert w_sc > 1.0
        assert w_sc > 3 * max(others)

    def test_scores_separate_correct_from_wrong(self):
        profiles, correct = self._informative_data()
        model = fit_logistic(profiles, correct)
        good = [model.raw_score(p) for p, c in zip(profiles, correct) if c]
        bad = [model.raw_score(p) for p, c in zip(profiles, correct) if not c]
        assert sum(good) / len(good) > sum(bad) / len(bad) + 0.3

    def test_is_deterministic(self):
        profiles, correct = self._informative_data(200)
        a = fit_logistic(profiles, correct)
        b = fit_logistic(profiles, correct)
        assert dict(a.weights) == dict(b.weights)
        assert a.bias == b.bias

    def test_keeps_missing_value(self):
        profiles, correct = self._informative_data(100)
        assert fit_logistic(profiles, correct, missing_value=0.3).missing_value == 0.3

    def test_uses_imputation_for_unavailable_signals(self):
        profiles, correct = self._informative_data(100)
        profiles[0] = make_profile(missing=SIGNAL_NAMES)
        model = fit_logistic(profiles, correct)
        assert all(math.isfinite(w) for w in model.weights.values())

    def test_validation(self):
        profiles, correct = self._informative_data(20)
        with pytest.raises(ValueError):
            fit_logistic(profiles, correct[:-1])
        with pytest.raises(ValueError):
            fit_logistic([], [])
        with pytest.raises(ValueError):
            fit_logistic(profiles, [True] * len(profiles))


@pytest.mark.unit
class TestBrier:
    def test_perfect_and_worst(self):
        assert brier_score([1.0, 0.0], [True, False]) == 0.0
        assert brier_score([0.0, 1.0], [True, False]) == 1.0

    def test_coin(self):
        assert brier_score([0.5, 0.5], [True, False]) == pytest.approx(0.25)

    def test_text_example(self):
        assert brier_score(TEN_SCORES, TEN_CORRECT) == pytest.approx(0.31064)

    def test_constant_predictor_at_base_rate(self):
        correct = [True] * 64 + [False] * 36
        assert brier_score([0.64] * 100, correct) == pytest.approx(0.64 * 0.36)

    @pytest.mark.parametrize(
        "scores, correct",
        [([], []), ([0.5], [True, False]), ([1.2], [True]), ([-0.1], [True]), ([float("nan")], [True])],
    )
    def test_validation(self, scores, correct):
        with pytest.raises(ValueError):
            brier_score(scores, correct)


@pytest.mark.unit
class TestReliabilityBins:
    def test_text_example(self):
        bins = reliability_bins(TEN_SCORES, TEN_CORRECT, n_bins=5)
        assert [b.count for b in bins] == [0, 1, 1, 2, 6]
        top = bins[-1]
        assert top.mean_confidence == pytest.approx(0.9016667, abs=1e-6)
        assert top.accuracy == pytest.approx(0.5)
        assert bins[3].mean_confidence == pytest.approx(0.675)
        assert bins[3].accuracy == pytest.approx(0.5)

    def test_bounds_and_empty_bins(self):
        bins = reliability_bins([0.5], [True], n_bins=4)
        assert [(b.lower, b.upper) for b in bins] == [(0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0)]
        assert bins[0].count == 0 and bins[0].mean_confidence == 0.0 and bins[0].accuracy == 0.0

    def test_edges_belong_to_extreme_bins(self):
        bins = reliability_bins([0.0, 1.0], [False, True], n_bins=10)
        assert bins[0].count == 1
        assert bins[-1].count == 1 and bins[-1].accuracy == 1.0

    def test_counts_sum_to_n(self):
        rng = random.Random(1)
        scores = [rng.random() for _ in range(137)]
        bins = reliability_bins(scores, [rng.random() < s for s in scores], n_bins=7)
        assert sum(b.count for b in bins) == 137

    def test_validation(self):
        with pytest.raises(ValueError):
            reliability_bins([0.5], [True], n_bins=0)
        with pytest.raises(ValueError):
            reliability_bins([0.5], [True, False])


@pytest.mark.unit
class TestECE:
    def test_text_example(self):
        assert expected_calibration_error(TEN_SCORES, TEN_CORRECT, n_bins=5) == pytest.approx(0.346)

    def test_story_overconfidence(self):
        # 0,9 при точности 64%: разрыв 0,26 целиком попадает в ECE
        correct = [True] * 64 + [False] * 36
        assert expected_calibration_error([0.9] * 100, correct) == pytest.approx(0.26)

    def test_weights_bins_by_size(self):
        scores = [0.9] * 80 + [0.5] * 20
        correct = [True] * 56 + [False] * 24 + [True] * 10 + [False] * 10
        assert expected_calibration_error(scores, correct, n_bins=10) == pytest.approx(0.16)

    def test_constant_predictor_is_perfectly_calibrated(self):
        correct = [True] * 50 + [False] * 50
        assert expected_calibration_error([0.5] * 100, correct) == pytest.approx(0.0)

    def test_perfect_scores(self):
        assert expected_calibration_error([1.0, 0.0], [True, False]) == pytest.approx(0.0)


@pytest.mark.unit
class TestCalibrationReport:
    def test_fields(self):
        report = calibration_report(TEN_SCORES, TEN_CORRECT, n_bins=5)
        assert isinstance(report, CalibrationReport)
        assert report.n == 10
        assert report.accuracy == pytest.approx(0.4)
        assert report.mean_confidence == pytest.approx(0.746)
        assert report.ece == pytest.approx(0.346)
        assert report.brier == pytest.approx(0.31064)
        assert len(report.bins) == 5
        assert isinstance(report.bins, tuple)


# ======================================================================
# Задание 2: калибровка, порог автоматизации, уровни
# ======================================================================


@pytest.mark.unit
class TestPav:
    def test_already_monotone(self):
        assert pav([1, 2, 3]) == [1, 2, 3]

    def test_pools_violation(self):
        assert pav([1, 3, 2, 4]) == pytest.approx([1, 2.5, 2.5, 4])

    def test_cascade_merge(self):
        assert pav([1, 5, 4, 3]) == pytest.approx([1, 4, 4, 4])

    def test_fully_decreasing(self):
        assert pav([3, 2, 1]) == pytest.approx([2, 2, 2])

    def test_weights(self):
        assert pav([3, 2], [1, 3]) == pytest.approx([2.25, 2.25])
        assert pav([1, 3, 2, 4], [1, 1, 2, 1]) == pytest.approx([1, 7 / 3, 7 / 3, 4])

    def test_empty(self):
        assert pav([]) == []

    def test_validation(self):
        with pytest.raises(ValueError):
            pav([1, 2], [1.0])
        with pytest.raises(ValueError):
            pav([1, 2], [1.0, 0.0])

    def test_properties_on_random_data(self):
        rng = random.Random(3)
        values = [rng.random() for _ in range(60)]
        weights = [rng.randint(1, 5) for _ in range(60)]
        fitted = pav(values, weights)
        assert all(a <= b + 1e-12 for a, b in zip(fitted, fitted[1:]))
        assert sum(v * w for v, w in zip(values, weights)) == pytest.approx(
            sum(f * w for f, w in zip(fitted, weights))
        )


@pytest.mark.unit
class TestIsotonicCalibrator:
    X = [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.97]
    Y = [False, True, False, False, True, True, False, True, True, True]

    def test_text_example_knots(self):
        cal = IsotonicCalibrator().fit(self.X, self.Y)
        values = [y for _, y in cal.knots]
        assert values == pytest.approx([0, 1 / 3, 1 / 3, 1 / 3, 2 / 3, 2 / 3, 2 / 3, 1, 1, 1])

    def test_predict_at_knots_and_between(self):
        cal = IsotonicCalibrator().fit(self.X, self.Y)
        assert cal.predict(0.55) == pytest.approx(0.0)
        assert cal.predict(0.575) == pytest.approx(1 / 6)
        assert cal.predict(0.78) == pytest.approx(2 / 3)
        assert cal.predict(0.925) == pytest.approx(1.0)

    def test_clamps_outside_training_range(self):
        cal = IsotonicCalibrator().fit(self.X, self.Y)
        assert cal.predict(0.0) == pytest.approx(0.0)
        assert cal.predict(1.0) == pytest.approx(1.0)

    def test_ties_are_averaged(self):
        cal = IsotonicCalibrator().fit([0.5, 0.5, 0.9], [True, False, True])
        assert cal.knots[0] == (0.5, pytest.approx(0.5))
        assert len(cal.knots) == 2

    def test_overconfident_scores_are_pulled_down(self):
        scores = [0.9] * 100
        correct = [True] * 64 + [False] * 36
        cal = IsotonicCalibrator().fit(scores, correct)
        assert cal.predict(0.9) == pytest.approx(0.64)

    def test_monotone_and_in_range(self):
        rng = random.Random(5)
        scores = [rng.random() for _ in range(300)]
        correct = [rng.random() < s * s for s in scores]
        cal = IsotonicCalibrator().fit(scores, correct)
        grid = [i / 100 for i in range(101)]
        out = cal.predict_many(grid)
        assert all(0.0 <= v <= 1.0 for v in out)
        assert all(a <= b + 1e-12 for a, b in zip(out, out[1:]))

    def test_order_of_input_does_not_matter(self):
        pairs = list(zip(self.X, self.Y))
        shuffled = pairs[:]
        random.Random(1).shuffle(shuffled)
        a = IsotonicCalibrator().fit(self.X, self.Y)
        b = IsotonicCalibrator().fit([p[0] for p in shuffled], [p[1] for p in shuffled])
        assert a.knots == b.knots

    def test_fit_returns_self_and_flag(self):
        cal = IsotonicCalibrator()
        assert cal.fitted is False
        assert cal.fit(self.X, self.Y) is cal
        assert cal.fitted is True

    def test_not_fitted_raises(self):
        with pytest.raises(RuntimeError):
            IsotonicCalibrator().predict(0.5)

    def test_min_samples(self):
        with pytest.raises(ValueError):
            IsotonicCalibrator(min_samples=20).fit(self.X, self.Y)
        with pytest.raises(ValueError):
            IsotonicCalibrator(min_samples=0)

    @pytest.mark.parametrize("bad", [-0.1, 1.1, float("nan")])
    def test_predict_validates_range(self, bad):
        cal = IsotonicCalibrator().fit(self.X, self.Y)
        with pytest.raises(ValueError):
            cal.predict(bad)


@pytest.mark.unit
class TestAutomationCurve:
    CONF = [0.9, 0.8, 0.7, 0.6]
    OK = [True, True, False, True]

    @staticmethod
    def fake_lower(successes: int, n: int) -> float:
        return successes / n - 0.1

    def test_default_thresholds_are_observed_values(self):
        points = automation_curve(self.CONF, self.OK, lower_bound=self.fake_lower)
        assert [p.threshold for p in points] == [0.6, 0.7, 0.8, 0.9]
        assert [p.automated for p in points] == [4, 3, 2, 1]
        assert [p.automation_rate for p in points] == [1.0, 0.75, 0.5, 0.25]
        assert [p.accuracy for p in points] == pytest.approx([0.75, 2 / 3, 1.0, 1.0])
        assert [p.accuracy_lower for p in points] == pytest.approx([0.65, 2 / 3 - 0.1, 0.9, 0.9])

    def test_threshold_is_inclusive(self):
        point = automation_curve(self.CONF, self.OK, [0.8], lower_bound=self.fake_lower)[0]
        assert point.automated == 2

    def test_custom_grid_is_sorted_and_unique(self):
        points = automation_curve(self.CONF, self.OK, [0.85, 0.5, 0.85], lower_bound=self.fake_lower)
        assert [p.threshold for p in points] == [0.5, 0.85]

    def test_empty_automation_does_not_call_lower_bound(self):
        calls = []

        def spy(successes, n):
            calls.append((successes, n))
            return 0.5

        point = automation_curve(self.CONF, self.OK, [0.95], lower_bound=spy)[0]
        assert calls == []
        assert (point.automated, point.automation_rate, point.accuracy, point.accuracy_lower) == (0, 0.0, 0.0, 0.0)

    def test_lower_bound_receives_successes_and_total(self):
        calls = []

        def spy(successes, n):
            calls.append((successes, n))
            return 0.0

        automation_curve(self.CONF, self.OK, [0.65], lower_bound=spy)
        assert calls == [(2, 3)]

    def test_validation(self):
        with pytest.raises(ValueError):
            automation_curve(self.CONF, self.OK, [1.5], lower_bound=self.fake_lower)
        with pytest.raises(ValueError):
            automation_curve([], [], lower_bound=self.fake_lower)

    def test_default_lower_bound_is_wilson(self):
        if wilson_lower_bound(1, 2) is None:
            pytest.skip("Сначала выполните задание про shadow.py (курс 5): wilson_lower_bound")
        point = automation_curve([0.9] * 100, [True] * 90 + [False] * 10, [0.5])[0]
        assert point.accuracy == pytest.approx(0.9)
        assert point.accuracy_lower == pytest.approx(wilson_lower_bound(90, 100))
        assert point.accuracy_lower < point.accuracy


@pytest.mark.unit
class TestChooseThreshold:
    @staticmethod
    def points() -> list[CurvePoint]:
        # accuracy_lower задан явно, чтобы тест не зависел от курса 5
        return [
            CurvePoint(0.70, 700, 0.70, 0.820, 0.790),
            CurvePoint(0.80, 450, 0.45, 0.911, 0.881),
            CurvePoint(0.90, 200, 0.20, 0.960, 0.923),
            CurvePoint(0.95, 50, 0.05, 1.000, 0.929),
        ]

    def test_lower_bound_is_conservative(self):
        choice = choose_threshold(self.points(), 0.90)
        assert choice.threshold == 0.90
        assert choice.reason == REASON_OK
        assert choice.point is not None and choice.point.automated == 200

    def test_point_estimate_picks_larger_automation(self):
        choice = choose_threshold(self.points(), 0.90, use_lower_bound=False)
        assert choice.threshold == 0.80

    def test_min_automated_filters_small_slices(self):
        points = [CurvePoint(0.95, 50, 0.05, 1.0, 0.929)]
        assert choose_threshold(points, 0.90, min_automated=100).reason == REASON_TOO_FEW
        assert choose_threshold(points, 0.90, min_automated=50).threshold == 0.95

    def test_unreachable_target(self):
        choice = choose_threshold(self.points(), 0.99)
        assert choice.threshold is None and choice.point is None
        assert choice.reason == REASON_UNREACHABLE

    def test_no_points(self):
        choice = choose_threshold([], 0.9)
        assert choice.threshold is None and choice.reason == REASON_TOO_FEW

    def test_tie_prefers_higher_threshold(self):
        points = [CurvePoint(0.80, 100, 0.5, 0.95, 0.93), CurvePoint(0.85, 100, 0.5, 0.97, 0.95)]
        assert choose_threshold(points, 0.9).threshold == 0.85

    def test_non_monotone_curve_still_picks_max_automation(self):
        points = [
            CurvePoint(0.6, 300, 0.6, 0.85, 0.80),
            CurvePoint(0.7, 250, 0.5, 0.95, 0.92),
            CurvePoint(0.8, 150, 0.3, 0.93, 0.90),
        ]
        assert choose_threshold(points, 0.9).threshold == 0.7

    @pytest.mark.parametrize("target", [0.0, -0.1, 1.5])
    def test_invalid_target(self, target):
        with pytest.raises(ValueError):
            choose_threshold(self.points(), target)

    def test_invalid_min_automated(self):
        with pytest.raises(ValueError):
            choose_threshold(self.points(), 0.9, min_automated=0)


@pytest.mark.unit
class TestLevels:
    def test_boundaries(self):
        levels = ConfidenceLevels(high=0.85, low=0.5)
        assert levels.level_for(1.0) == LEVEL_HIGH
        assert levels.level_for(0.85) == LEVEL_HIGH
        assert levels.level_for(0.8499) == LEVEL_MEDIUM
        assert levels.level_for(0.5) == LEVEL_MEDIUM
        assert levels.level_for(0.4999) == LEVEL_LOW
        assert levels.level_for(0.0) == LEVEL_LOW

    def test_default_levels(self):
        assert DEFAULT_LEVELS == ConfidenceLevels(0.85, 0.5)

    def test_custom_threshold_from_curve(self):
        levels = ConfidenceLevels(high=0.9, low=0.6)
        assert levels.level_for(0.88) == LEVEL_MEDIUM

    @pytest.mark.parametrize("high, low", [(0.4, 0.5), (1.1, 0.5), (0.8, 0.0), (0.8, -0.1)])
    def test_invalid_levels(self, high, low):
        with pytest.raises(ValueError):
            ConfidenceLevels(high=high, low=low)

    @pytest.mark.parametrize("bad", [-0.01, 1.01, float("nan")])
    def test_invalid_confidence(self, bad):
        with pytest.raises(ValueError):
            DEFAULT_LEVELS.level_for(bad)


@pytest.mark.unit
class TestScorer:
    def test_uncalibrated_result(self):
        scorer = ConfidenceScorer()
        profile = make_profile({SIGNAL_RETRIEVAL_QUALITY: 0.1}, missing=(SIGNAL_SELF_CONSISTENCY,))
        result = scorer.score(profile)
        assert scorer.is_calibrated is False
        assert result.calibrated is False
        assert result.confidence == result.raw == pytest.approx(DEFAULT_MODEL.raw_score(profile))
        assert result.missing == (SIGNAL_SELF_CONSISTENCY,)
        assert result.level == DEFAULT_LEVELS.level_for(result.confidence)

    def test_calibrate_returns_new_scorer(self):
        profiles, correct = make_dataset(300, seed=1)
        base = ConfidenceScorer()
        calibrated = base.calibrate(profiles, correct)
        assert base.is_calibrated is False
        assert calibrated is not base
        assert calibrated.is_calibrated is True
        assert calibrated.model is base.model and calibrated.levels is base.levels

    def test_level_follows_calibrated_confidence(self):
        profiles = [make_profile() for _ in range(40)]
        scorer = ConfidenceScorer().calibrate(profiles, [False] * 40)
        result = scorer.score(make_profile())
        assert result.raw > 0.9               # сырая оценка высокая ...
        assert result.confidence == pytest.approx(0.0)   # ... но на исходах такие ответы всегда неверны
        assert result.level == LEVEL_LOW
        assert result.calibrated is True

    def test_calibrate_min_samples(self):
        profiles, correct = make_dataset(30, seed=2)
        with pytest.raises(ValueError):
            ConfidenceScorer().calibrate(profiles, correct, min_samples=100)

    def test_result_to_dict_is_json(self):
        result = ConfidenceScorer().score(make_profile(missing=(SIGNAL_AMBIGUITY,)))
        data = result.to_dict()
        assert set(data) == {"raw", "confidence", "level", "calibrated", "missing"}
        assert data["missing"] == [SIGNAL_AMBIGUITY]
        json.dumps(data)

    def test_custom_levels_used(self):
        scorer = ConfidenceScorer(levels=ConfidenceLevels(high=0.999, low=0.99))
        assert scorer.score(make_profile()).level == LEVEL_LOW


@pytest.mark.unit
class TestCalibrationStatus:
    @staticmethod
    def report(n: int, ece: float) -> CalibrationReport:
        return CalibrationReport(n=n, accuracy=0.7, mean_confidence=0.7, ece=ece, brier=0.2, bins=())

    def test_insufficient_data_wins(self):
        assert calibration_status(self.report(150, 0.30)) == STATUS_INSUFFICIENT

    def test_recalibrate_when_ece_grows(self):
        assert calibration_status(self.report(500, 0.06)) == STATUS_RECALIBRATE

    def test_ok_at_boundary(self):
        assert calibration_status(self.report(500, 0.05)) == STATUS_OK
        assert calibration_status(self.report(200, 0.02)) == STATUS_OK

    def test_custom_limits(self):
        assert calibration_status(self.report(50, 0.03), max_ece=0.02, min_samples=50) == STATUS_RECALIBRATE


@pytest.mark.unit
class TestEndToEnd:
    """Сквозной сценарий на синтетических данных: наивная уверенность -> калибровка -> порог -> уровни."""

    @pytest.fixture(scope="class")
    def world(self):
        fit_p, fit_y = make_dataset(3000, seed=101)
        thr_p, thr_y = make_dataset(3000, seed=102)
        test_p, test_y = make_dataset(3000, seed=103)
        scorer = ConfidenceScorer().calibrate(fit_p, fit_y)
        return scorer, (thr_p, thr_y), (test_p, test_y)

    def test_raw_scores_are_overconfident(self, world):
        scorer, _, (test_p, test_y) = world
        raw = [scorer.model.raw_score(p) for p in test_p]
        report = calibration_report(raw, test_y)
        assert report.mean_confidence > report.accuracy + 0.1
        assert report.ece > 0.1

    def test_calibration_fixes_ece_and_brier_on_holdout(self, world):
        scorer, _, (test_p, test_y) = world
        raw = [scorer.model.raw_score(p) for p in test_p]
        cal = [scorer.score(p).confidence for p in test_p]
        before, after = calibration_report(raw, test_y), calibration_report(cal, test_y)
        assert after.ece < 0.05
        assert after.ece < before.ece / 3
        assert after.brier < before.brier

    def test_naive_threshold_misses_target_but_calibrated_hits_it(self, world):
        scorer, (thr_p, thr_y), (test_p, test_y) = world
        raw_test = [scorer.model.raw_score(p) for p in test_p]
        naive = automation_curve(raw_test, test_y, [0.85])[0]
        assert naive.automation_rate > 0.5
        assert naive.accuracy < 0.85            # порог 0,85 «на глаз» не даёт точности 85%

        cal_thr = [scorer.score(p).confidence for p in thr_p]
        choice = choose_threshold(automation_curve(cal_thr, thr_y), 0.85)
        assert choice.reason == REASON_OK and choice.threshold is not None
        cal_test = [scorer.score(p).confidence for p in test_p]
        point = automation_curve(cal_test, test_y, [choice.threshold])[0]
        assert point.accuracy >= 0.85            # порог, выбранный на отложенной выборке, держится на новой
        assert 0.05 < point.automation_rate < naive.automation_rate

    def test_levels_are_ordered_by_accuracy(self, world):
        scorer, _, (test_p, test_y) = world
        buckets: dict[str, list[bool]] = {LEVEL_HIGH: [], LEVEL_MEDIUM: [], LEVEL_LOW: []}
        for p, y in zip(test_p, test_y):
            buckets[scorer.score(p).level].append(y)
        acc = {k: sum(v) / len(v) for k, v in buckets.items() if v}
        assert set(acc) == {LEVEL_HIGH, LEVEL_MEDIUM, LEVEL_LOW}
        assert acc[LEVEL_HIGH] > acc[LEVEL_MEDIUM] > acc[LEVEL_LOW]

    def test_logistic_model_beats_heuristic_brier(self, world):
        scorer, _, (test_p, test_y) = world
        fit_p, fit_y = make_dataset(3000, seed=101)
        fitted = fit_logistic(fit_p, fit_y)
        heur = brier_score([scorer.model.raw_score(p) for p in test_p], test_y)
        learned = brier_score([fitted.raw_score(p) for p in test_p], test_y)
        assert learned < heur


@pytest.mark.integration
class TestAuditData:
    """Нужны реальные проверенные операторами исходы: запустите вручную."""

    def test_calibration_on_audit_sample(self):
        pytest.skip("Требуется выгрузка исходов из очереди проверки (урок 7.1) — запустите вручную")
