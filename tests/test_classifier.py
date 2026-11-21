import json
import math
import os
import zlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.routing.classifier import (
    CLASSES,
    DEFAULT_CLASS_MODELS,
    ClassifierReport,
    ClassifierRouter,
    EmbeddingClassifier,
    LabeledExample,
    Prediction,
    ThresholdPoint,
    cosine,
    evaluate_classifier,
    resolve_class,
    sweep_thresholds,
)
from app.routing.cost import UnknownModelError
from app.routing.router import RouteDecision, RouteRequest, Router

HARD_SAMPLE_PATH = Path(__file__).resolve().parent.parent / "data" / "request_log_hard.jsonl"

SMALL = "small-local"
MID = "mid-domestic"
STRONG = "strong-default"


# --------------------------------------------------------------------------
# Вспомогательные средства: тесты не скачивают модели и не ходят в сеть.
# --------------------------------------------------------------------------

def vec(angle_deg: float) -> list[float]:
    """Единичный вектор на плоскости: класс «живёт» в своём направлении."""
    a = math.radians(angle_deg)
    return [math.cos(a), math.sin(a)]


class DictEmbedder:
    """Точно управляемое векторное представление: текст -> заранее заданный вектор."""

    def __init__(self, table):
        self.table = dict(table)
        self.calls = []

    def __call__(self, text):
        self.calls.append(text)
        return self.table[text]


class HashingEmbedder:
    """Детерминированная замена настоящей модели: символьные триграммы и основы слов
    в хешированном пространстве. Ничего не скачивает, одинаково работает на любой машине."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def __call__(self, text):
        t = " " + " ".join(text.lower().replace("ё", "е").split()) + " "
        v = [0.0] * self.dim
        for i in range(len(t) - 2):
            v[zlib.crc32(t[i:i + 3].encode()) % self.dim] += 1.0
        for w in t.split():
            v[zlib.crc32(("w:" + w).encode()) % self.dim] += 2.0
            v[zlib.crc32(("p:" + w[:5]).encode()) % self.dim] += 2.0
        return v


class FakeRegistry:
    def __init__(self, specs):
        self._specs = specs

    def get(self, name):
        try:
            return self._specs[name]
        except KeyError:
            raise UnknownModelError(name) from None


def make_registry(strong_pd=False, mid_pd=True, small_pd=True):
    return FakeRegistry(
        {
            SMALL: SimpleNamespace(name=SMALL, personal_data_allowed=small_pd),
            MID: SimpleNamespace(name=MID, personal_data_allowed=mid_pd),
            STRONG: SimpleNamespace(name=STRONG, personal_data_allowed=strong_pd),
        }
    )


# Небольшой обучающий набор на плоскости: простые около 0-10 градусов, средний — 40, сложные — 80-90.
TABLE = {
    "s1": vec(0), "s2": vec(10), "m1": vec(40), "c1": vec(80), "c2": vec(90), "c3": vec(85),
    "q-near-simple": vec(5),      # соседи: s1, s2, m1 -> доля «простых» ≈ 0,71
    "q-clear-complex": vec(88),   # соседи: c2, c3, c1 -> все «сложные»
    "q-far": vec(170),            # далеко от всего обученного
    "q-ortho": vec(80),           # почти перпендикулярно простым примерам
    "q-clear-complex ИНН 7701234567": vec(88),   # то же, но с персональными данными
    "q-near-simple ИНН 7701234567": vec(5),
}
EXAMPLES = [
    LabeledExample("s1", "simple", intent="reference"),
    LabeledExample("s2", "simple", intent="reference"),
    LabeledExample("m1", "medium", intent="calculation"),
    LabeledExample("c1", "complex", intent="analytics"),
    LabeledExample("c2", "complex", intent="analytics"),
    LabeledExample("c3", "complex", intent="analytics"),
]


def make_classifier(**kw):
    params = dict(k=3, threshold=0.75, min_similarity=0.35)
    params.update(kw)
    clf = EmbeddingClassifier(embed=DictEmbedder(TABLE), **params)
    return clf.fit(EXAMPLES)


def load_hard_sample():
    rows = []
    with HARD_SAMPLE_PATH.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def hard_examples():
    return [LabeledExample(r["text"], r["category"], r["intent"]) for r in load_hard_sample()]


def split_hard():
    ex = hard_examples()
    train = [e for i, e in enumerate(ex) if i % 4 != 0]
    test = [e for i, e in enumerate(ex) if i % 4 == 0]
    return train, test


# --------------------------------------------------------------------------
# Данные урока
# --------------------------------------------------------------------------

@pytest.mark.unit
class TestHardSampleFile:
    def test_sample_is_well_formed(self):
        rows = load_hard_sample()
        assert len(rows) >= 90
        for r in rows:
            assert r["category"] in CLASSES
            assert r["text"].strip() and r["intent"]
        assert len({r["request_id"] for r in rows}) == len(rows)

    def test_sample_has_short_complex_and_long_simple(self):
        rows = load_hard_sample()
        short_complex = [r for r in rows if r["category"] == "complex" and len(r["text"]) <= 55]
        long_simple = [r for r in rows if r["category"] == "simple" and len(r["text"]) > 55]
        assert len(short_complex) >= 15
        assert len(long_simple) >= 5


# --------------------------------------------------------------------------
# Задание 1: классификатор
# --------------------------------------------------------------------------

@pytest.mark.unit
class TestCosine:
    def test_identical_and_orthogonal(self):
        assert cosine([1.0, 2.0], [1.0, 2.0]) == pytest.approx(1.0)
        assert cosine([1.0, 0.0], [0.0, 3.0]) == pytest.approx(0.0)

    def test_scale_invariant(self):
        assert cosine([1.0, 1.0], [5.0, 5.0]) == pytest.approx(1.0)

    def test_zero_vector_gives_zero(self):
        assert cosine([0.0, 0.0], [1.0, 1.0]) == 0.0


@pytest.mark.unit
class TestResolveClass:
    def test_confident_keeps_top_class(self):
        assert resolve_class("simple", 0.9, "medium", 0.8, 0.75, 0.35) == ("simple", False)

    def test_threshold_is_inclusive(self):
        assert resolve_class("simple", 0.75, "medium", 0.8, 0.75, 0.35) == ("simple", False)

    def test_unsure_takes_highest_neighbor_class(self):
        assert resolve_class("simple", 0.6, "medium", 0.8, 0.75, 0.35) == ("medium", True)

    def test_unsure_but_highest_equals_top_is_not_escalation(self):
        assert resolve_class("complex", 0.5, "complex", 0.8, 0.75, 0.35) == ("complex", False)

    def test_far_from_everything_goes_to_top_class(self):
        # Даже при высокой доле голосов: «на что-то известное не похоже» — самый высокий класс.
        assert resolve_class("simple", 1.0, "simple", 0.2, 0.75, 0.35) == ("complex", True)


@pytest.mark.unit
class TestEmbeddingClassifierSetup:
    def test_invalid_parameters(self):
        e = DictEmbedder(TABLE)
        with pytest.raises(ValueError):
            EmbeddingClassifier(embed=e, k=0)
        with pytest.raises(ValueError):
            EmbeddingClassifier(embed=e, threshold=0.0)
        with pytest.raises(ValueError):
            EmbeddingClassifier(embed=e, threshold=1.5)
        with pytest.raises(ValueError):
            EmbeddingClassifier(embed=e, min_similarity=-0.1)

    def test_predict_before_fit_fails(self):
        clf = EmbeddingClassifier(embed=DictEmbedder(TABLE))
        assert clf.is_fitted is False
        with pytest.raises(RuntimeError):
            clf.predict("s1")

    def test_fit_rejects_empty_and_unknown_class(self):
        clf = EmbeddingClassifier(embed=DictEmbedder(TABLE))
        with pytest.raises(ValueError):
            clf.fit([])
        with pytest.raises(ValueError):
            clf.fit([LabeledExample("s1", "hard")])

    def test_fit_rejects_blank_text(self):
        clf = EmbeddingClassifier(embed=DictEmbedder(TABLE))
        with pytest.raises(ValueError):
            clf.fit([LabeledExample("   ", "simple")])

    def test_fit_returns_self_and_marks_fitted(self):
        clf = EmbeddingClassifier(embed=DictEmbedder(TABLE), k=3)
        assert clf.fit(EXAMPLES) is clf
        assert clf.is_fitted is True


@pytest.mark.unit
class TestEmbeddingClassifierPredict:
    def test_confident_prediction(self):
        clf = make_classifier()
        p = clf.predict("q-clear-complex")
        assert isinstance(p, Prediction)
        assert p.complexity == "complex" and p.top_class == "complex"
        assert p.confidence > 0.75
        assert p.escalated is False
        assert p.best_similarity == pytest.approx(math.cos(math.radians(2)), abs=1e-6)

    def test_unsure_prediction_is_escalated_to_highest_neighbor_class(self):
        clf = make_classifier()
        p = clf.predict("q-near-simple")
        assert p.top_class == "simple"
        assert p.confidence == pytest.approx(0.709, abs=0.005)
        assert p.highest_class == "medium"
        assert p.complexity == "medium" and p.escalated is True

    def test_lower_threshold_removes_escalation(self):
        clf = make_classifier(threshold=0.7)
        p = clf.predict("q-near-simple")
        assert p.complexity == "simple" and p.escalated is False

    def test_k_limits_neighbors(self):
        clf = make_classifier(k=2)
        p = clf.predict("q-near-simple")
        # Только s1 и s2: голоса единогласны.
        assert p.confidence == pytest.approx(1.0)
        assert p.highest_class == "simple"
        assert p.complexity == "simple"

    def test_k_larger_than_training_set_uses_all_examples(self):
        clf = make_classifier(k=50)
        p = clf.predict("q-clear-complex")
        assert p.highest_class == "complex"
        assert 0.0 < p.confidence <= 1.0

    def test_query_far_from_all_examples_goes_to_top_class(self):
        # Обучены только простые запросы; новый запрос почти перпендикулярен им.
        clf = EmbeddingClassifier(embed=DictEmbedder(TABLE), k=2, min_similarity=0.35)
        clf.fit([LabeledExample("s1", "simple"), LabeledExample("s2", "simple")])
        p = clf.predict("q-ortho")
        assert p.top_class == "simple" and p.best_similarity < 0.35
        assert p.complexity == "complex" and p.escalated is True

    def test_blank_text_is_treated_as_unclear(self):
        clf = make_classifier()
        p = clf.predict("   ")
        assert p.complexity == "complex"
        assert p.confidence == 0.0

    def test_intent_is_majority_among_neighbors(self):
        clf = make_classifier(k=2)
        p = clf.predict("q-near-simple")
        assert p.intent == "reference"
        assert p.intent_confidence == pytest.approx(1.0)

    def test_unsure_intent_is_unknown(self):
        clf = make_classifier(threshold=0.95)
        p = clf.predict("q-near-simple")  # соседи: reference, reference, calculation
        assert p.intent == "unknown"
        assert 0.0 < p.intent_confidence < 0.95

    def test_no_intent_labels_gives_none(self):
        clf = EmbeddingClassifier(embed=DictEmbedder(TABLE), k=2).fit(
            [LabeledExample("s1", "simple"), LabeledExample("c2", "complex")]
        )
        p = clf.predict("q-clear-complex")
        assert p.intent is None and p.intent_confidence == 0.0

    def test_preprocess_is_applied_to_examples_and_queries(self):
        embedder = DictEmbedder(TABLE)
        clf = EmbeddingClassifier(embed=embedder, k=3, preprocess=lambda t: t.strip().lower())
        clf.fit([LabeledExample("  S1 ", "simple"), LabeledExample("C2", "complex")])
        p = clf.predict(" Q-CLEAR-COMPLEX ")
        assert p.complexity == "complex"
        assert set(embedder.calls) == {"s1", "c2", "q-clear-complex"}

    def test_deterministic(self):
        clf = make_classifier()
        assert clf.predict("q-near-simple") == clf.predict("q-near-simple")


@pytest.mark.unit
class TestClassifierOnHardSample:
    """Короткие сложные запросы — то, на чём правила из урока 3.1 ошибались."""

    def fitted(self, **kw):
        train, _ = split_hard()
        params = dict(k=3, min_similarity=0.2)
        params.update(kw)
        return EmbeddingClassifier(embed=HashingEmbedder(), **params).fit(train)

    def test_short_complex_question_from_the_incident_is_not_routed_down(self):
        clf = self.fitted()
        p = clf.predict("Почему упали продажи кефира в Сибири?")
        assert p.complexity == "complex"

    def test_greeting_stays_simple(self):
        clf = self.fitted()
        assert clf.predict("Как заказать справку о доходах?").complexity == "simple"

    def test_holdout_has_no_dangerous_errors_on_complex(self):
        _, test = split_hard()
        clf = self.fitted()
        complex_test = [e for e in test if e.complexity == "complex"]
        assert len(complex_test) >= 5
        classes = [clf.predict(e.text).complexity for e in complex_test]
        down = [c for c in classes if c != "complex"]
        assert len(down) <= len(complex_test) * 0.15


# --------------------------------------------------------------------------
# Задание 2: оценка и маршрутизатор
# --------------------------------------------------------------------------

@pytest.mark.unit
class TestClassifierReport:
    def make(self):
        conf = {
            "simple": {"simple": 6, "medium": 1, "complex": 1},
            "medium": {"simple": 1, "medium": 3, "complex": 0},
            "complex": {"simple": 0, "medium": 1, "complex": 3},
        }
        return ClassifierReport(total=16, confusion=conf, escalated=4)

    def test_accuracy(self):
        assert self.make().accuracy == pytest.approx(12 / 16)

    def test_under_and_over(self):
        r = self.make()
        assert r.under_routed == 2     # medium->simple, complex->medium
        assert r.over_routed == 2      # simple->medium, simple->complex
        assert r.under_rate == pytest.approx(2 / 16)
        assert r.over_rate == pytest.approx(2 / 16)

    def test_under_rate_for_class(self):
        r = self.make()
        assert r.under_rate_for("complex") == pytest.approx(1 / 4)
        assert r.under_rate_for("simple") == 0.0   # ниже простого класса нет

    def test_escalated_share(self):
        assert self.make().escalated_share == pytest.approx(0.25)

    def test_empty_report_has_zero_rates(self):
        empty = {t: {p: 0 for p in CLASSES} for t in CLASSES}
        r = ClassifierReport(total=0, confusion=empty)
        assert r.accuracy == 0.0 and r.under_rate == 0.0 and r.over_rate == 0.0
        assert r.escalated_share == 0.0 and r.under_rate_for("complex") == 0.0


@pytest.mark.unit
class TestEvaluateClassifier:
    def test_confusion_matrix_has_all_cells(self):
        clf = make_classifier()
        examples = [
            LabeledExample("q-clear-complex", "complex"),
            LabeledExample("q-near-simple", "simple"),   # уйдёт вверх: «неуверенно — выше»
        ]
        report = evaluate_classifier(clf, examples)
        assert report.total == 2
        assert report.confusion["complex"]["complex"] == 1
        assert report.confusion["simple"]["medium"] == 1
        assert set(report.confusion) == set(CLASSES)
        assert all(set(row) == set(CLASSES) for row in report.confusion.values())
        assert report.escalated == 1
        assert report.over_routed == 1 and report.under_routed == 0

    def test_unknown_label_is_an_error(self):
        clf = make_classifier()
        with pytest.raises(ValueError):
            evaluate_classifier(clf, [LabeledExample("q-near-simple", "hard")])

    def test_empty_examples_give_empty_report(self):
        report = evaluate_classifier(make_classifier(), [])
        assert report.total == 0

    def test_holdout_of_hard_sample_has_few_dangerous_errors(self):
        train, test = split_hard()
        clf = EmbeddingClassifier(embed=HashingEmbedder(), k=3, min_similarity=0.2).fit(train)
        report = evaluate_classifier(clf, test)
        assert report.total == len(test)
        assert report.under_rate_for("complex") <= 0.15
        assert report.under_rate <= 0.1


@pytest.mark.unit
class TestSweepThresholds:
    def test_one_point_per_threshold_in_given_order(self):
        clf = make_classifier()
        examples = [LabeledExample("q-near-simple", "simple")]
        points = sweep_thresholds(clf, examples, [0.9, 0.5])
        assert [p.threshold for p in points] == [0.9, 0.5]
        assert all(isinstance(p, ThresholdPoint) for p in points)

    def test_threshold_changes_escalation(self):
        clf = make_classifier()
        examples = [LabeledExample("q-near-simple", "simple")]
        low, high = sweep_thresholds(clf, examples, [0.5, 0.9])
        assert low.report.escalated == 0 and low.report.accuracy == 1.0
        assert high.report.escalated == 1 and high.report.over_routed == 1

    def test_does_not_change_classifier_threshold(self):
        clf = make_classifier()
        sweep_thresholds(clf, [LabeledExample("q-near-simple", "simple")], [0.99])
        assert clf.threshold == 0.75

    def test_embeds_each_example_once(self):
        clf = make_classifier()
        before = len(clf.embed.calls)
        sweep_thresholds(clf, [LabeledExample("q-near-simple", "simple")], [0.5, 0.6, 0.7, 0.8, 0.9])
        assert len(clf.embed.calls) - before == 1

    def test_no_thresholds(self):
        assert sweep_thresholds(make_classifier(), [LabeledExample("q-near-simple", "simple")], []) == []

    def test_higher_threshold_never_increases_downward_errors(self):
        train, test = split_hard()
        clf = EmbeddingClassifier(embed=HashingEmbedder(), k=3, min_similarity=0.2).fit(train)
        points = sweep_thresholds(clf, test, [0.3, 0.5, 0.7, 0.9, 1.0])
        under = [p.report.under_routed for p in points]
        escalated = [p.report.escalated for p in points]
        assert under == sorted(under, reverse=True)
        assert escalated == sorted(escalated)


@pytest.mark.unit
class TestClassifierRouterSetup:
    def test_is_a_router(self):
        router = ClassifierRouter(make_registry(), make_classifier())
        assert isinstance(router, Router)

    def test_unfitted_classifier_is_an_error(self):
        clf = EmbeddingClassifier(embed=DictEmbedder(TABLE))
        with pytest.raises(ValueError):
            ClassifierRouter(make_registry(), clf)

    def test_model_missing_in_registry_fails_at_startup(self):
        registry = FakeRegistry({SMALL: SimpleNamespace(personal_data_allowed=True)})
        with pytest.raises(UnknownModelError):
            ClassifierRouter(registry, make_classifier())

    def test_class_models_must_cover_all_classes(self):
        with pytest.raises(ValueError):
            ClassifierRouter(make_registry(), make_classifier(), class_models={"simple": SMALL, "complex": STRONG})

    def test_at_least_one_model_must_allow_personal_data(self):
        registry = make_registry(strong_pd=False, mid_pd=False, small_pd=False)
        with pytest.raises(ValueError):
            ClassifierRouter(registry, make_classifier())

    def test_default_mapping_matches_registry_names(self):
        assert DEFAULT_CLASS_MODELS == {"simple": SMALL, "medium": MID, "complex": STRONG}


@pytest.mark.unit
class TestClassifierRouterRoute:
    def build(self, **kw):
        kw.setdefault("pd_detector", lambda t: ["inn"] if "ИНН" in t else [])
        return ClassifierRouter(make_registry(), make_classifier(), **kw)

    def test_confident_class_goes_to_its_model(self):
        d = self.build().route(RouteRequest(text="q-clear-complex"))
        assert isinstance(d, RouteDecision)
        assert d.model == STRONG and d.request_class == "complex"
        assert d.reason == "class:complex"
        assert d.fallback_model is None

    def test_cheap_decision_has_strong_fallback(self):
        router = ClassifierRouter(make_registry(), make_classifier(threshold=0.7), pd_detector=lambda t: [])
        d = router.route(RouteRequest(text="q-near-simple"))
        assert d.model == SMALL and d.request_class == "simple"
        assert d.fallback_model == STRONG

    def test_unsure_goes_up_and_is_explained(self):
        d = self.build().route(RouteRequest(text="q-near-simple"))
        assert d.model == MID and d.request_class == "medium"
        assert d.reason == "unsure:simple->medium"
        assert d.fallback_model == STRONG

    def test_attachments_force_strong_model(self):
        d = self.build().route(RouteRequest(text="q-near-simple", attachments=2))
        assert d.model == STRONG and d.request_class == "complex"
        assert d.reason == "attachments:2"

    def test_personal_data_in_complex_request_goes_to_allowed_model(self):
        d = self.build().route(RouteRequest(text="q-clear-complex ИНН 7701234567"))
        # сильная модель не принимает персональные данные: берём ближайшую допустимую
        assert d.model == MID
        assert d.request_class == "complex"
        assert d.reason == "personal_data:inn"
        assert d.fallback_model is None

    def test_personal_data_in_simple_request_only_removes_fallback(self):
        router = ClassifierRouter(
            make_registry(), make_classifier(threshold=0.7), pd_detector=lambda t: ["inn"] if "ИНН" in t else []
        )
        d = router.route(RouteRequest(text="q-near-simple ИНН 7701234567"))
        assert d.model == SMALL and d.reason == "class:simple"
        assert d.fallback_model is None  # сильную модель с персональными данными использовать нельзя

    def test_classifier_error_goes_to_top_class(self):
        clf = make_classifier()
        router = ClassifierRouter(make_registry(), clf, pd_detector=lambda t: [])
        d = router.route(RouteRequest(text="нет такого текста в таблице"))   # DictEmbedder -> KeyError
        assert d.model == STRONG and d.request_class == "complex"
        assert d.reason == "classifier_error"

    def test_request_is_not_modified(self):
        req = RouteRequest(text="q-near-simple", request_id="r1", department="hr")
        self.build().route(req)
        assert (req.text, req.request_id, req.department, req.attachments) == ("q-near-simple", "r1", "hr", 0)


@pytest.mark.integration
class TestClassifierWithRealEncoder:
    """Нужны sentence-transformers и скачанная модель. Запуск вручную:
    ROUTING_ENCODER=paraphrase-multilingual-MiniLM-L12-v2 pytest tests/test_classifier.py -m integration
    Косинусные сходства у разных моделей лежат в разных диапазонах: min_similarity подбирают под модель."""

    def test_short_complex_question_is_not_routed_down(self):
        model_name = os.environ.get("ROUTING_ENCODER")
        if not model_name:
            pytest.skip("Задайте ROUTING_ENCODER=<имя модели> — запускается вручную")
        st = pytest.importorskip("sentence_transformers")
        model = st.SentenceTransformer(model_name)
        clf = EmbeddingClassifier(embed=lambda t: model.encode(t).tolist(), k=5, min_similarity=0.0)
        clf.fit(hard_examples())
        prediction = clf.predict("Почему упали продажи кефира в Сибири?")
        assert prediction.complexity == "complex"
