import json
import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta

import numpy as np
import pytest

from app.evaluation.cases import EvalCase
from app.evaluation.datasets import EvalDataset
from app.evaluation.slices import build_coverage_matrix
from app.flywheel.drift import (
    COVER_EMPTY,
    COVER_OK,
    COVER_THIN,
    LEVEL_CRITICAL,
    LEVEL_OK,
    LEVEL_WARNING,
    REASON_REVIEW_EXPIRED,
    REASON_SOURCE_CHANGED,
    STATUS_MODERATE,
    STATUS_SIGNIFICANT,
    STATUS_STABLE,
    TASK_ADD_CASES,
    TASK_REVIEW_LABELS,
    TASK_REVIEW_REFERENCE,
    ClusterConfig,
    ClusterCoverage,
    StaleReference,
    DriftConfig,
    PsiResult,
    assign_to_centroids,
    build_drift_report,
    build_tasks,
    classify_psi,
    cluster_coverage,
    distribution,
    jensen_shannon,
    kmeans_cosine,
    label_drift,
    normalize,
    overall_level,
    psi,
    stale_references,
)

TODAY = date(2026, 12, 1)

# ---------------------------------------------------------------- фейки

AXES = {"refund": 0, "order_status": 1, "tariff": 2, "faq": 3, "contract": 4, "kassa": 5, "express": 6}
KEYWORDS = (
    ("касс", "kassa"),
    ("экспресс", "express"),
    ("возврат", "refund"),
    ("заказ", "order_status"),
    ("тариф", "tariff"),
    ("договор", "contract"),
)


def intent_of(text: str) -> str:
    low = text.lower()
    for key, intent in KEYWORDS:
        if key in low:
            return intent
    return "faq"


@dataclass
class Pred:
    intent: str | None


class FakeClassifier:
    def predict(self, text):
        return Pred(intent_of(text))


class FakeEmbedder:
    """Вектор = ось intent-а + малый детерминированный шум от текста."""

    def __init__(self):
        self.calls = []

    def embed(self, texts):
        self.calls.append(list(texts))
        out = np.zeros((len(texts), 8))
        for i, text in enumerate(texts):
            out[i, AXES[intent_of(text)]] = 1.0
            out[i, 7] = 0.02 * ((sum(map(ord, text)) % 7) + 1)
        return out


@dataclass
class StaleDoc:
    doc_id: str
    staleness_seconds: float


class FakeDetector:
    """Повторяет контракт StalenessDetector курса 2: lag > threshold -> устарел."""

    def __init__(self, threshold_seconds=3600):
        self.threshold_seconds = threshold_seconds
        self.calls = []

    def get_stale_documents(self, documents, index_last_updated):
        self.calls.append((documents, index_last_updated))
        out = []
        for doc in documents:
            lag = (doc["last_modified"] - index_last_updated).total_seconds()
            if lag > self.threshold_seconds:
                out.append(StaleDoc(doc["id"], lag))
        return out


def make_case(cid, text, intent, risk="medium", reviewed_at="2026-11-20", doc_ids=None):
    meta = {}
    if reviewed_at is not None:
        meta["reviewed_at"] = reviewed_at
    if doc_ids is not None:
        meta["doc_ids"] = list(doc_ids)
    return EvalCase(case_id=cid, input=text, slices={"intent": intent, "risk": risk}, metadata=meta)


OLD = [("refund", "high", "Хочу возврат за заказ"), ("order_status", "low", "Где мой заказ"),
       ("tariff", "medium", "Сколько стоит тариф"), ("faq", "low", "Как сменить пароль"),
       ("contract", "high", "Когда истекает договор")]
RISK = {"refund": "high", "contract": "high", "tariff": "medium", "order_status": "low", "faq": "low",
        "kassa": "medium", "express": "medium"}


def story_dataset(n_per_old=30, reviewed_at="2026-11-20"):
    cases = []
    for intent, risk, text in OLD:
        for i in range(n_per_old):
            cases.append(make_case(f"{intent}-{i}", f"{text} {i}", intent, risk, reviewed_at))
    return EvalDataset("support", tuple(cases))


def story_traffic():
    """100 запросов: 65 про старые темы, 20 — «Касса Лайт», 15 — «Доставка Экспресс»."""
    texts = []
    shares = {"refund": 20, "order_status": 16, "tariff": 13, "faq": 10, "contract": 6}
    base = {t[0]: t[2] for t in OLD}
    for intent, n in shares.items():
        texts += [f"{base[intent]} {i}" for i in range(n)]
    texts += [f"Подключить Касса Лайт вариант {i}" for i in range(20)]
    texts += [f"Доставка Экспресс не приехала {i}" for i in range(15)]
    return texts


# ---------------------------------------------------------------- задание 1


@pytest.mark.unit
class TestDistribution:
    def test_normalize_scales_counts(self):
        assert normalize({"a": 2, "b": 6}) == {"a": 0.25, "b": 0.75}

    @pytest.mark.parametrize(
        "bad",
        [{}, {"a": 0}, {"a": -1, "b": 2}, {"a": float("nan")}, {"a": float("inf")}, {"": 1.0}],
    )
    def test_normalize_rejects_bad(self, bad):
        with pytest.raises(ValueError):
            normalize(bad)

    def test_distribution_shares_sorted(self):
        d = distribution(["b", "a", "b", "b"])
        assert d == {"a": 0.25, "b": 0.75}
        assert list(d) == ["a", "b"]

    def test_distribution_empty(self):
        assert distribution([]) == {}


@pytest.mark.unit
class TestPsi:
    def test_identical_is_zero(self):
        r = psi({"a": 0.5, "b": 0.5}, {"a": 5, "b": 5})
        assert r.value == pytest.approx(0.0, abs=1e-12)
        assert r.status == STATUS_STABLE

    def test_known_value(self):
        r = psi({"a": 0.5, "b": 0.5}, {"a": 0.8, "b": 0.2})
        assert r.value == pytest.approx(0.4158883, abs=1e-6)
        assert r.status == STATUS_SIGNIFICANT

    def test_symmetric(self):
        p, q = {"a": 0.7, "b": 0.2, "c": 0.1}, {"a": 0.4, "b": 0.4, "c": 0.2}
        assert psi(p, q).value == pytest.approx(psi(q, p).value)

    def test_small_shift_is_stable(self):
        assert psi({"a": 0.5, "b": 0.5}, {"a": 0.55, "b": 0.45}).value == pytest.approx(0.0100335, abs=1e-6)
        assert psi({"a": 0.5, "b": 0.5}, {"a": 0.55, "b": 0.45}).status == STATUS_STABLE

    def test_moderate_status(self):
        r = psi({"a": 0.5, "b": 0.5}, {"a": 0.7, "b": 0.3})
        assert r.value == pytest.approx(0.1695, abs=1e-3)
        assert STATUS_MODERATE == r.status

    def test_empty_bucket_uses_epsilon(self):
        r = psi({"a": 1.0}, {"a": 0.8, "new": 0.2}, epsilon=1e-3)
        assert math.isfinite(r.value)
        new = next(c for c in r.contributions if c.category == "new")
        assert new.expected == pytest.approx(1e-3)
        assert new.value == pytest.approx((0.2 - 1e-3) * math.log(0.2 / 1e-3))

    def test_story_shift(self):
        old = {"refund": 0.30, "order_status": 0.25, "tariff": 0.20, "faq": 0.15, "contract": 0.10}
        new = {k: v * 0.65 for k, v in old.items()}
        new.update({"kassa": 0.20, "express": 0.15})
        r = psi(old, new)
        assert r.value == pytest.approx(2.766, abs=0.001)
        assert r.status == STATUS_SIGNIFICANT
        assert [c.category for c in r.top(2)] == ["kassa", "express"]
        # чувствительность к epsilon: порядок величины тот же, но число другое
        assert psi(old, new, epsilon=1e-2).value == pytest.approx(1.099, abs=0.001)

    def test_contributions_sorted_and_sum(self):
        r = psi({"a": 0.5, "b": 0.3, "c": 0.2}, {"a": 0.2, "b": 0.3, "d": 0.5})
        values = [c.value for c in r.contributions]
        assert values == sorted(values, reverse=True)
        assert sum(values) == pytest.approx(r.value)
        assert {c.category for c in r.contributions} == {"a", "b", "c", "d"}

    def test_custom_thresholds(self):
        r = psi({"a": 0.5, "b": 0.5}, {"a": 0.55, "b": 0.45}, stable=0.005, significant=0.5)
        assert r.status == STATUS_MODERATE

    @pytest.mark.parametrize("eps", [0, -1e-3, 1.0, 2.0])
    def test_bad_epsilon(self, eps):
        with pytest.raises(ValueError):
            psi({"a": 1}, {"a": 1}, epsilon=eps)

    def test_empty_inputs(self):
        with pytest.raises(ValueError):
            psi({}, {"a": 1})
        with pytest.raises(ValueError):
            psi({"a": 1}, {})


@pytest.mark.unit
class TestClassifyAndJs:
    @pytest.mark.parametrize(
        "value,status",
        [(0.0, STATUS_STABLE), (0.0999, STATUS_STABLE), (0.1, STATUS_MODERATE), (0.25, STATUS_MODERATE),
         (0.2501, STATUS_SIGNIFICANT), (3.0, STATUS_SIGNIFICANT)],
    )
    def test_boundaries(self, value, status):
        assert classify_psi(value) == status

    def test_bad_args(self):
        with pytest.raises(ValueError):
            classify_psi(-0.1)
        with pytest.raises(ValueError):
            classify_psi(0.1, stable=0.3, significant=0.2)

    def test_js_identical_and_disjoint(self):
        assert jensen_shannon({"a": 1, "b": 1}, {"a": 2, "b": 2}) == pytest.approx(0.0, abs=1e-12)
        assert jensen_shannon({"a": 1}, {"b": 1}) == pytest.approx(1.0)

    def test_js_symmetric_and_bounded(self):
        p, q = {"a": 0.7, "b": 0.3}, {"a": 0.2, "b": 0.5, "c": 0.3}
        assert jensen_shannon(p, q) == pytest.approx(jensen_shannon(q, p))
        assert 0 < jensen_shannon(p, q) < 1

    def test_js_story_value(self):
        old = {"refund": 0.30, "order_status": 0.25, "tariff": 0.20, "faq": 0.15, "contract": 0.10}
        new = {k: v * 0.65 for k, v in old.items()}
        new.update({"kassa": 0.20, "express": 0.15})
        assert jensen_shannon(old, new) == pytest.approx(0.2020, abs=1e-3)


@pytest.mark.unit
class TestLabelDrift:
    BEFORE = {f"c{i}": "pass" for i in range(8)} | {"c8": "fail", "c9": "fail"}

    def test_no_change(self):
        r = label_drift(self.BEFORE, dict(self.BEFORE))
        assert r.n_flipped == 0 and r.flip_rate == 0.0 and not r.drifted
        assert r.pass_rate_before == r.pass_rate_after == 0.8

    def test_flips_and_pass_rates(self):
        after = dict(self.BEFORE)
        after["c0"] = "fail"
        after["c1"] = "fail"
        after["c8"] = "pass"
        r = label_drift(self.BEFORE, after)
        assert r.n_compared == 10
        assert r.n_flipped == 3
        assert r.flip_rate == pytest.approx(0.3)
        assert r.flipped_ids == ("c0", "c1", "c8")
        assert r.pass_rate_before == pytest.approx(0.8)
        assert r.pass_rate_after == pytest.approx(0.7)
        assert r.drifted

    def test_threshold_is_strict(self):
        after = dict(self.BEFORE)
        after["c0"] = "fail"  # 1 из 10 == 0.1
        assert not label_drift(self.BEFORE, after, max_flip_rate=0.1).drifted
        assert label_drift(self.BEFORE, after, max_flip_rate=0.05).drifted

    def test_missing_ids_reported(self):
        after = {k: v for k, v in self.BEFORE.items() if k != "c9"} | {"c99": "pass"}
        r = label_drift(self.BEFORE, after)
        assert r.n_compared == 9
        assert r.missing_ids == ("c9", "c99")

    def test_no_common_ids(self):
        with pytest.raises(ValueError):
            label_drift({"a": "pass"}, {"b": "pass"})

    def test_bad_threshold(self):
        with pytest.raises(ValueError):
            label_drift({"a": "pass"}, {"a": "pass"}, max_flip_rate=1.0)


def blobs(centers, per=5, seed=1):
    rng = np.random.default_rng(seed)
    rows, truth = [], []
    for j, c in enumerate(centers):
        for _ in range(per):
            rows.append(np.asarray(c, float) + rng.normal(0, 0.03, size=len(c)))
            truth.append(j)
    return np.array(rows), np.array(truth)


@pytest.mark.unit
class TestKMeans:
    CENTERS = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]

    def test_recovers_clusters(self):
        x, truth = blobs(self.CENTERS)
        r = kmeans_cosine(x, 3)
        assert r.centroids.shape == (3, 3)
        # метки совпадают с истиной с точностью до перестановки номеров
        for j in range(3):
            assert len(set(r.labels[truth == j])) == 1
        assert len(set(r.labels)) == 3

    def test_centroids_unit_length(self):
        x, _ = blobs(self.CENTERS)
        r = kmeans_cosine(x * 7.5, 3)
        assert np.allclose(np.linalg.norm(r.centroids, axis=1), 1.0)

    def test_deterministic(self):
        x, _ = blobs(self.CENTERS)
        a, b = kmeans_cosine(x, 3), kmeans_cosine(x, 3)
        assert np.array_equal(a.labels, b.labels) and np.allclose(a.centroids, b.centroids)

    def test_scale_invariant(self):
        x, _ = blobs(self.CENTERS)
        assert np.array_equal(kmeans_cosine(x, 3).labels, kmeans_cosine(x * np.arange(1, 16)[:, None], 3).labels)

    def test_k_larger_than_n(self):
        r = kmeans_cosine(np.eye(3), 10)
        assert r.centroids.shape[0] == 3

    def test_k_one(self):
        x, _ = blobs(self.CENTERS)
        assert set(kmeans_cosine(x, 1).labels) == {0}

    @pytest.mark.parametrize("bad", [np.zeros((0, 3)), np.zeros((3, 3)), np.array([1.0, 2.0]),
                                     np.array([[1.0, np.nan]])])
    def test_bad_vectors(self, bad):
        with pytest.raises(ValueError):
            kmeans_cosine(bad, 2)

    def test_bad_k(self):
        with pytest.raises(ValueError):
            kmeans_cosine(np.eye(3), 0)

    def test_assign_returns_similarities(self):
        c = np.eye(3)
        labels, sims = assign_to_centroids(np.array([[2.0, 0, 0], [1, 1, 0], [0, 0, 5]]), c)
        assert list(labels) == [0, 0, 2]
        assert sims == pytest.approx([1.0, 1 / math.sqrt(2), 1.0])


# ---------------------------------------------------------------- задание 2


@pytest.mark.unit
class TestClusterCoverage:
    def run(self, traffic, cases, **kw):
        cfg = ClusterConfig(k=kw.pop("k", 4), **kw)
        return cluster_coverage(traffic, cases, FakeEmbedder(), cfg)

    def test_uncovered_new_topics(self):
        cases = [t for t in [c.input for c in story_dataset()]]
        result = self.run(story_traffic(), cases, k=7)
        by_intent = {intent_of(c.examples[0]): c for c in result}
        assert by_intent["kassa"].status == COVER_EMPTY
        assert by_intent["express"].status == COVER_EMPTY
        assert by_intent["kassa"].cases == 0
        assert by_intent["kassa"].traffic_share == pytest.approx(0.20)
        assert by_intent["express"].traffic_share == pytest.approx(0.15)
        assert by_intent["refund"].status == COVER_OK
        assert sum(c.traffic_share for c in result) == pytest.approx(1.0)
        assert sum(c.uncovered for c in result) == 2

    def test_thin_cluster(self):
        traffic = [f"Хочу возврат {i}" for i in range(50)] + [f"Касса Лайт {i}" for i in range(50)]
        cases = [f"возврат {i}" for i in range(95)] + [f"касса {i}" for i in range(5)]
        result = self.run(traffic, cases, k=2)
        kassa = next(c for c in result if "касс" in c.examples[0].lower())
        assert kassa.cases == 5
        assert kassa.case_share == pytest.approx(0.05)
        assert kassa.status == COVER_THIN  # 0.05 / 0.5 = 0.1 < 0.25
        refund = next(c for c in result if c is not kassa)
        assert refund.status == COVER_OK

    def test_ratio_boundary_is_ok(self):
        traffic = [f"возврат {i}" for i in range(50)] + [f"касса {i}" for i in range(50)]
        cases = [f"возврат {i}" for i in range(75)] + [f"касса {i}" for i in range(25)]
        result = self.run(traffic, cases, k=2)
        assert all(c.status == COVER_OK for c in result)  # 0.25 / 0.5 = 0.5 >= 0.25

    def test_far_case_does_not_cover(self):
        traffic = [f"касса {i}" for i in range(10)]
        cases = [f"возврат {i}" for i in range(10)]  # ортогональный центроид
        result = self.run(traffic, cases, k=1)
        assert result[0].cases == 0 and result[0].status == COVER_EMPTY
        loose = self.run(traffic, cases, k=1, min_similarity=-1.0)
        assert loose[0].cases == 10 and loose[0].status == COVER_OK

    def test_minor_cluster_ignored(self):
        traffic = [f"возврат {i}" for i in range(98)] + ["касса 1", "касса 2"]
        cases = [f"возврат {i}" for i in range(20)]
        result = self.run(traffic, cases, k=2)
        minor = next(c for c in result if c.size == 2)
        assert minor.traffic_share == pytest.approx(0.02)
        strict = self.run(traffic, cases, k=2, min_traffic_share=0.05)
        assert next(c for c in strict if c.size == 2).status == COVER_OK
        flagged = self.run(traffic, cases, k=2, min_traffic_share=0.01)
        assert next(c for c in flagged if c.size == 2).status == COVER_EMPTY

    def test_examples_are_central_and_limited(self):
        traffic = [f"касса {i}" for i in range(10)]
        result = self.run(traffic, [], k=1, n_examples=2)
        assert len(result[0].examples) == 2
        assert all(e in traffic for e in result[0].examples)

    def test_no_cases_all_empty(self):
        result = self.run(story_traffic(), [], k=7)
        assert all(c.status == COVER_EMPTY for c in result)

    def test_empty_traffic(self):
        assert self.run([], ["a"]) == ()

    def test_bad_embedder_shape(self):
        class Bad:
            def embed(self, texts):
                return np.ones((1, 3))

        with pytest.raises(ValueError):
            cluster_coverage(["a", "b"], [], Bad(), ClusterConfig(k=1))

    def test_config_validation(self):
        with pytest.raises(ValueError):
            ClusterConfig(k=0)
        with pytest.raises(ValueError):
            ClusterConfig(thin_ratio=0)


def dated(days_ago, hours=0):
    return datetime(2026, 11, 20) + timedelta(days=days_ago, hours=hours)


@pytest.mark.unit
class TestStaleReferences:
    def dataset(self):
        return EvalDataset("kb", (
            make_case("a", "Срок возврата", "refund", reviewed_at="2026-11-20", doc_ids=["policy-refund"]),
            make_case("b", "Тариф Про", "tariff", reviewed_at="2026-11-20", doc_ids=["tariff-pro", "tariff-faq"]),
            make_case("c", "Договор", "contract", reviewed_at="2026-05-01", doc_ids=["contract-std"]),
            make_case("d", "Как оплатить", "faq", reviewed_at="2026-11-25"),
            make_case("e", "Без даты", "faq", reviewed_at=None, doc_ids=["policy-refund"]),
            make_case("f", "Неизвестный документ", "faq", reviewed_at="2026-11-20", doc_ids=["missing-doc"]),
        ))

    DOCS = {
        "policy-refund": datetime(2026, 11, 28),                   # после пересмотра кейса a
        "tariff-pro": datetime(2026, 11, 20, 0, 30),               # 30 минут — в пределах порога
        "tariff-faq": datetime(2026, 11, 22),                      # 2 суток — устарел
        "contract-std": datetime(2026, 3, 1),                      # старше пересмотра
    }

    def test_source_changed(self):
        det = FakeDetector(threshold_seconds=3600)
        result = stale_references(self.dataset(), self.DOCS, det, today=TODAY)
        by_id = {s.case_id: s for s in result}
        assert set(by_id) == {"a", "b"}
        assert by_id["a"].reasons == (REASON_SOURCE_CHANGED,)
        assert by_id["a"].doc_ids == ("policy-refund",)
        assert by_id["a"].staleness_seconds == pytest.approx(8 * 86400)
        assert by_id["a"].reviewed_at == "2026-11-20"
        assert by_id["b"].doc_ids == ("tariff-faq",)  # tariff-pro в пределах порога
        assert by_id["b"].staleness_seconds == pytest.approx(2 * 86400)

    def test_detector_gets_review_date_per_case(self):
        det = FakeDetector()
        stale_references(self.dataset(), self.DOCS, det, today=TODAY)
        dates = {call[1] for call in det.calls}
        assert dates == {datetime(2026, 11, 20), datetime(2026, 5, 1)}
        assert all(set(d) == {"id", "last_modified"} for call in det.calls for d in call[0])

    def test_unknown_docs_and_missing_date_not_checked_by_detector(self):
        det = FakeDetector()
        stale_references(self.dataset(), self.DOCS, det, today=TODAY)
        asked = [d["id"] for call in det.calls for d in call[0]]
        assert "missing-doc" not in asked
        assert asked.count("policy-refund") == 1  # кейс «e» без reviewed_at не проверяется

    def test_review_expired_via_find_stale(self):
        det = FakeDetector()
        result = stale_references(self.dataset(), self.DOCS, det, today=TODAY, max_age_days=90)
        by_id = {s.case_id: s for s in result}
        assert by_id["c"].reasons == (REASON_REVIEW_EXPIRED,)
        assert by_id["e"].reasons == (REASON_REVIEW_EXPIRED,)  # нет reviewed_at — устарел, как в find_stale
        assert by_id["a"].reasons == (REASON_SOURCE_CHANGED,)
        assert "d" not in by_id and "f" not in by_id

    def test_both_reasons(self):
        ds = EvalDataset("kb", (make_case("x", "q", "faq", reviewed_at="2026-01-01", doc_ids=["d1"]),))
        result = stale_references(ds, {"d1": datetime(2026, 6, 1)}, FakeDetector(), today=TODAY, max_age_days=30)
        assert result[0].reasons == (REASON_SOURCE_CHANGED, REASON_REVIEW_EXPIRED)

    def test_without_detector_only_age(self):
        result = stale_references(self.dataset(), None, None, today=TODAY, max_age_days=90)
        assert [s.case_id for s in result] == ["c", "e"]
        assert stale_references(self.dataset(), None, None, today=TODAY) == []

    def test_sorted_by_case_id(self):
        result = stale_references(self.dataset(), self.DOCS, FakeDetector(), today=TODAY, max_age_days=90)
        assert [s.case_id for s in result] == sorted(s.case_id for s in result)


def StaleRef(case_id):
    return StaleReference(case_id, (REASON_SOURCE_CHANGED,), ("doc-1",), 10.0, "2026-01-01")


def cluster(cid, share, cases, status, examples=("q1", "q2")):
    return ClusterCoverage(cid, int(share * 100), share, cases, cases / 100, status, tuple(examples))


@pytest.mark.unit
class TestBuildTasks:
    def matrix(self):
        ds = story_dataset(n_per_old=10)  # по 10 кейсов в старых ячейках
        traffic = {("refund", "high"): 0.3, ("faq", "low"): 0.2, ("kassa", "medium"): 0.5}
        return build_coverage_matrix(list(ds), traffic)

    def test_cluster_tasks(self):
        clusters = [cluster(0, 0.2, 0, COVER_EMPTY), cluster(1, 0.15, 3, COVER_THIN), cluster(2, 0.65, 50, COVER_OK)]
        tasks = build_tasks(clusters, build_coverage_matrix([], {}), [], None, min_cases_per_cluster=20)
        assert [t.task_id for t in tasks] == ["drift-cluster-0", "drift-cluster-1"]
        t0, t1 = tasks
        assert t0.kind == TASK_ADD_CASES and t0.target == "cluster:0"
        assert t0.needed == 20 and t1.needed == 17
        assert t0.priority == pytest.approx(0.2)
        assert t0.examples == ("q1", "q2")

    def test_cell_tasks_from_matrix(self):
        tasks = build_tasks([], self.matrix(), [], None)
        ids = [t.task_id for t in tasks]
        assert ids == ["drift-cell-kassa-medium", "drift-cell-refund-high", "drift-cell-faq-low"]
        kassa = tasks[0]
        assert kassa.needed == 30 and kassa.priority == pytest.approx(0.5)
        assert tasks[1].needed == 50  # high: 60 - 10

    def test_stale_and_label_tasks(self):
        stale = [StaleRef("c1"), StaleRef("c2")]
        ld = label_drift({"a": "pass", "b": "pass", "c": "pass"}, {"a": "fail", "b": "fail", "c": "pass"})
        tasks = build_tasks([], build_coverage_matrix([], {}), stale, ld)
        assert [t.task_id for t in tasks] == ["drift-labels", "drift-reference-c1", "drift-reference-c2"]
        assert tasks[0].kind == TASK_REVIEW_LABELS and tasks[0].needed == 2
        assert tasks[0].examples == ("a", "b")
        assert tasks[1].kind == TASK_REVIEW_REFERENCE and tasks[1].target == "case:c1"
        assert tasks[1].examples == ("doc-1",)

    def test_no_label_task_without_drift(self):
        same = label_drift({"a": "pass"}, {"a": "pass"})
        assert build_tasks([], build_coverage_matrix([], {}), [], same) == []

    def test_existing_ids_skipped(self):
        clusters = [cluster(0, 0.2, 0, COVER_EMPTY), cluster(1, 0.15, 0, COVER_EMPTY)]
        tasks = build_tasks(clusters, build_coverage_matrix([], {}), [], None,
                            existing_task_ids={"drift-cluster-0"})
        assert [t.task_id for t in tasks] == ["drift-cluster-1"]

    def test_sorted_by_priority_then_kind_then_id(self):
        clusters = [cluster(1, 0.1, 0, COVER_EMPTY), cluster(0, 0.4, 0, COVER_EMPTY)]
        tasks = build_tasks(clusters, build_coverage_matrix([], {}), [StaleRef("z")], None)
        assert [t.task_id for t in tasks] == ["drift-cluster-0", "drift-cluster-1", "drift-reference-z"]

    def test_to_dict_is_json(self):
        t = build_tasks([cluster(0, 0.2, 0, COVER_EMPTY)], build_coverage_matrix([], {}), [], None)[0]
        d = json.loads(json.dumps(t.to_dict()))
        assert d["task_id"] == "drift-cluster-0" and d["examples"] == ["q1", "q2"]

    def test_bad_min_cases(self):
        with pytest.raises(ValueError):
            build_tasks([], build_coverage_matrix([], {}), [], None, min_cases_per_cluster=0)


@pytest.mark.unit
class TestOverallLevel:
    def r(self, status):
        return PsiResult(0.0, status, ())

    def test_levels(self):
        assert overall_level(self.r(STATUS_STABLE), 0.0) == LEVEL_OK
        assert overall_level(self.r(STATUS_MODERATE), 0.0) == LEVEL_WARNING
        assert overall_level(self.r(STATUS_SIGNIFICANT), 0.0) == LEVEL_CRITICAL
        assert overall_level(self.r(STATUS_STABLE), 0.10) == LEVEL_WARNING
        assert overall_level(self.r(STATUS_STABLE), 0.09) == LEVEL_OK
        assert overall_level(self.r(STATUS_STABLE), 0.25) == LEVEL_CRITICAL
        assert overall_level(self.r(STATUS_STABLE), 0.0, has_stale=True) == LEVEL_WARNING
        assert overall_level(self.r(STATUS_STABLE), 0.0, labels_drifted=True) == LEVEL_WARNING

    def test_critical_wins(self):
        assert overall_level(self.r(STATUS_MODERATE), 0.3, has_stale=True) == LEVEL_CRITICAL

    def test_custom_config(self):
        cfg = DriftConfig(uncovered_warning=0.02, uncovered_critical=0.05)
        assert overall_level(self.r(STATUS_STABLE), 0.03, config=cfg) == LEVEL_WARNING
        assert overall_level(self.r(STATUS_STABLE), 0.06, config=cfg) == LEVEL_CRITICAL


@pytest.mark.unit
class TestReport:
    def build(self, **kw):
        base = dict(
            classifier=FakeClassifier(), embedder=FakeEmbedder(), today=TODAY, window_days=30,
            config=DriftConfig(cluster=ClusterConfig(k=7), max_age_days=None), risk_by_intent=RISK,
        )
        base.update(kw)
        return build_drift_report(story_dataset(), story_traffic(), **base)

    def test_story_report(self):
        rep = self.build()
        assert rep.level == LEVEL_CRITICAL
        assert rep.n_traffic == 100 and rep.n_cases == 150 and rep.window_days == 30
        assert rep.as_of == "2026-12-01"
        assert rep.dataset_version == story_dataset().version
        assert rep.intent_psi.status == STATUS_SIGNIFICANT
        assert rep.intent_psi.value > 1.0
        assert [c.category for c in rep.intent_psi.top(2)] == ["kassa", "express"]
        assert rep.new_intents == (("kassa", pytest.approx(0.20)), ("express", pytest.approx(0.15)))
        assert 0 < rep.js_divergence < 1
        assert rep.uncovered_cluster_share == pytest.approx(0.35)
        assert len(rep.uncovered_clusters) == 2
        assert rep.coverage.empty_traffic_share == pytest.approx(0.35)

    def test_story_tasks(self):
        rep = self.build()
        ids = [t.task_id for t in rep.tasks]
        assert "drift-cell-kassa-medium" in ids and "drift-cell-express-medium" in ids
        kinds = {t.kind for t in rep.tasks}
        assert kinds == {TASK_ADD_CASES}
        assert sum(1 for t in rep.tasks if t.target.startswith("cluster:")) == 2
        cluster_task = next(t for t in rep.tasks if t.target.startswith("cluster:") and "касс" in t.examples[0].lower())
        assert cluster_task.needed == 20 and cluster_task.priority == pytest.approx(0.20)
        priorities = [t.priority for t in rep.tasks]
        assert priorities == sorted(priorities, reverse=True)

    def test_idempotent_with_existing_tasks(self):
        first = self.build()
        again = self.build(existing_task_ids={t.task_id for t in first.tasks})
        assert again.tasks == ()
        assert again.level == first.level  # состояние дрейфа не зависит от того, что задачи уже заведены

    def test_stable_world(self):
        texts = []
        base = {t[0]: t[2] for t in OLD}
        for intent, n in {"refund": 20, "order_status": 20, "tariff": 20, "faq": 20, "contract": 20}.items():
            texts += [f"{base[intent]} {i}" for i in range(n)]
        rep = build_drift_report(
            story_dataset(n_per_old=60), texts, classifier=FakeClassifier(), embedder=FakeEmbedder(), today=TODAY,
            window_days=7, config=DriftConfig(cluster=ClusterConfig(k=5), max_age_days=90), risk_by_intent=RISK,
        )
        assert rep.intent_psi.status == STATUS_STABLE
        assert rep.level == LEVEL_OK
        assert rep.tasks == () and rep.new_intents == () and rep.uncovered_clusters == ()

    def test_stale_and_label_drift_in_report(self):
        ds = story_dataset()
        cases = list(ds)
        cases[0] = make_case("refund-0", "Хочу возврат за заказ 0", "refund", "high", "2026-11-01", ["policy"])
        ds = ds.evolve(replace=[cases[0]])
        rep = build_drift_report(
            ds, story_traffic(), classifier=FakeClassifier(), embedder=FakeEmbedder(), today=TODAY, window_days=30,
            config=DriftConfig(cluster=ClusterConfig(k=7), max_age_days=None), risk_by_intent=RISK,
            doc_modified={"policy": datetime(2026, 11, 20)}, detector=FakeDetector(),
            verdicts_before={"v1": "pass", "v2": "pass", "v3": "pass", "v4": "fail"},
            verdicts_after={"v1": "fail", "v2": "pass", "v3": "pass", "v4": "fail"},
        )
        assert [s.case_id for s in rep.stale] == ["refund-0"]
        assert rep.label_drift is not None and rep.label_drift.drifted
        kinds = {t.kind for t in rep.tasks}
        assert kinds == {TASK_ADD_CASES, TASK_REVIEW_REFERENCE, TASK_REVIEW_LABELS}

    def test_age_only_without_detector(self):
        rep = self.build(config=DriftConfig(cluster=ClusterConfig(k=7), max_age_days=10))
        assert len(rep.stale) == 150  # все кейсы пересмотрены 11 дней назад
        assert rep.stale[0].reasons == (REASON_REVIEW_EXPIRED,)

    def test_to_dict_json_roundtrip(self):
        rep = self.build()
        d = json.loads(json.dumps(rep.to_dict()))
        assert d["level"] == LEVEL_CRITICAL
        assert d["query_drift"]["status"] == STATUS_SIGNIFICANT
        assert d["query_drift"]["new_intents"][0]["intent"] == "kassa"
        assert d["coverage"]["empty_traffic_share"] == pytest.approx(0.35)
        assert d["uncovered_cluster_share"] == pytest.approx(0.35)
        assert len(d["clusters"]) == len(rep.clusters)
        assert d["label_drift"] is None
        assert len(d["tasks"]) == len(rep.tasks)

    def test_input_validation(self):
        with pytest.raises(ValueError):
            build_drift_report(story_dataset(), [], classifier=FakeClassifier(), embedder=FakeEmbedder(),
                               today=TODAY, window_days=30)
        with pytest.raises(ValueError):
            build_drift_report(EvalDataset("e", ()), ["q"], classifier=FakeClassifier(), embedder=FakeEmbedder(),
                               today=TODAY, window_days=30)
        with pytest.raises(ValueError):
            build_drift_report(story_dataset(), ["q"], classifier=FakeClassifier(), embedder=FakeEmbedder(),
                               today=TODAY, window_days=0)

    def test_embedder_called_for_traffic_and_cases(self):
        emb = FakeEmbedder()
        self.build(embedder=emb)
        assert [len(c) for c in emb.calls] == [100, 150]
