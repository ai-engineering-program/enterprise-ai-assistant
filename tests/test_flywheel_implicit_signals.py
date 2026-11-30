import json
import math
import random

import pytest

from app.evaluation.cases import SystemVersion
from app.flywheel.feedback import RATING_DOWN, RATING_UP, FeedbackEvent
from app.flywheel.implicit_signals import (
    DEFAULT_WEIGHTS,
    EVT_ASSISTANT_ANSWER,
    EVT_COPY,
    EVT_HANDOFF,
    EVT_OPERATOR_SENT,
    EVT_SESSION_END,
    EVT_SOURCE_CLICK,
    EVT_USER_MESSAGE,
    LABEL_RESOLVED,
    LABEL_UNCERTAIN,
    LABEL_UNRESOLVED,
    SIG_ABANDONED,
    SIG_COPY,
    SIG_DRAFT_ACCEPTED,
    SIG_DRAFT_EDIT,
    SIG_ESCALATION,
    SIG_EXPLICIT_DOWN,
    SIG_EXPLICIT_UP,
    SIG_REFORMULATION,
    SIG_REPEAT_CONTACT,
    SIG_SOURCE_CLICK,
    SIGNAL_NAMES,
    ExtractorConfig,
    ImplicitSignal,
    LabeledSession,
    OutcomeConfig,
    OutcomeScorer,
    Session,
    SessionEvent,
    SignalExtractor,
    SignalWeights,
    aggregate_features,
    brier_score,
    collect_explicit,
    draft_edit_signals,
    evaluate_session,
    find_repeat_contacts,
    fit_weights,
    normalized_edit_distance,
    regularized_loss,
    sigmoid,
    signal_rates,
)

SYSTEM = SystemVersion("support-v7", "model-m")


# ------------------------------------------------------------------------------------------
# Вспомогательные объекты: fake-детектор с тем же контрактом, что у ReformulationDetector
# ------------------------------------------------------------------------------------------


class FakeDetector:
    """Сходство по словам (Жаккар) вместо эмбеддингов; окно и «последний запрос» — как в курсе 5."""

    def __init__(self, clock, window_s=300.0, similarity=0.5):
        self.clock = clock
        self.window_s = window_s
        self.similarity = similarity
        self.last = {}
        self.seen_ids = []

    def observe(self, user_id, request_id, text):
        self.seen_ids.append(request_id)
        if not text.strip():
            return None
        now = self.clock()
        words = set(text.lower().split())
        result = None
        prev = self.last.get(user_id)
        if prev is not None:
            at, prev_words, prev_id = prev
            union = words | prev_words
            sim = len(words & prev_words) / len(union) if union else 0.0
            if now - at <= self.window_s and sim >= self.similarity:
                result = prev_id
        self.last[user_id] = (now, words, request_id)
        return result


class BrokenDetector:
    def __init__(self, clock):
        pass

    def observe(self, user_id, request_id, text):
        raise RuntimeError("embedder down")


class Factory:
    def __init__(self, cls=FakeDetector, **kw):
        self.cls = cls
        self.kw = kw
        self.created = []

    def __call__(self, clock):
        det = self.cls(clock, **self.kw)
        self.created.append(det)
        return det


class FakeLookup:
    def __init__(self, events=(), fail=False):
        self.by_trace = {}
        for e in events:
            self.by_trace.setdefault(e.trace_id, []).append(e)
        self.fail = fail
        self.calls = []

    def for_trace(self, trace_id):
        self.calls.append(trace_id)
        if self.fail:
            raise RuntimeError("store down")
        return list(self.by_trace.get(trace_id, []))


def fb(trace_id, rating, at=500.0, event_id=None):
    return FeedbackEvent(
        event_id=event_id or f"fb-{trace_id}-{rating}",
        trace_id=trace_id,
        request_id=f"req-{trace_id}",
        user_hash="h",
        rating=rating,
        created_at=at,
        system=SYSTEM,
    )


def ev(kind, at, trace_id="", text=""):
    return SessionEvent(kind, at, trace_id, text)


def sess(events, sid="s1", user="u1", topic=""):
    return Session(sid, user, tuple(events), topic=topic)


NOW = 100_000.0  # «сейчас» для проверки закрытости сессии; события раньше на много часов


def extractor(factory=None, config=None, now=NOW):
    return SignalExtractor(factory or Factory(), config, clock=lambda: now)


def names(signals):
    return [s.name for s in signals]


def sig(name, at=0.0, trace_id="t", strength=1.0):
    return ImplicitSignal(name, at, trace_id, strength)


# ------------------------------------------------------------------------------------------
# Контракт данных (готово): страховка от поломки заготовок
# ------------------------------------------------------------------------------------------


@pytest.mark.unit
class TestContracts:
    def test_unknown_event_kind_rejected(self):
        with pytest.raises(ValueError):
            SessionEvent("click_everything", 1.0)

    def test_session_sorts_events_and_lists_traces(self):
        s = sess([ev(EVT_COPY, 30, "t2"), ev(EVT_USER_MESSAGE, 10, "t1", "a"), ev(EVT_ASSISTANT_ANSWER, 20, "t1")])
        assert [e.at for e in s.events] == [10, 20, 30]
        assert s.trace_ids == ("t1", "t2")
        assert (s.started_at, s.ended_at) == (10, 30)

    def test_signal_validates_name_and_strength(self):
        with pytest.raises(ValueError):
            ImplicitSignal("vibes", 1.0)
        with pytest.raises(ValueError):
            ImplicitSignal(SIG_COPY, 1.0, strength=1.5)

    def test_brier_score(self):
        assert brier_score([1.0, 0.0], [True, False]) == 0.0
        assert brier_score([0.5, 0.5], [True, False]) == pytest.approx(0.25)


# ------------------------------------------------------------------------------------------
# Задание 1: расстояние правки, извлечение сигналов из сессии
# ------------------------------------------------------------------------------------------


@pytest.mark.unit
class TestEditDistance:
    def test_identical_is_zero(self):
        assert normalized_edit_distance("Возврат в течение 14 дней", "Возврат в течение 14 дней") == 0.0

    def test_classic_levenshtein(self):
        # kitten -> sitting: 3 правки, длина максимума 7
        assert normalized_edit_distance("kitten", "sitting") == pytest.approx(3 / 7)

    def test_whitespace_is_ignored(self):
        assert normalized_edit_distance("Добрый  день,\nкак дела", "Добрый день, как дела  ") == 0.0

    def test_case_is_not_ignored(self):
        assert normalized_edit_distance("Москва", "москва") == pytest.approx(1 / 6)

    def test_empty_cases(self):
        assert normalized_edit_distance("", "") == 0.0
        assert normalized_edit_distance("   ", "") == 0.0
        assert normalized_edit_distance("текст", "") == 1.0
        assert normalized_edit_distance("", "текст") == 1.0

    def test_symmetric_and_bounded(self):
        a, b = "Верните деньги в течение 10 дней", "Деньги вернём за 10 рабочих дней"
        d = normalized_edit_distance(a, b)
        assert d == pytest.approx(normalized_edit_distance(b, a))
        assert 0.0 < d < 1.0

    def test_total_rewrite_is_one(self):
        assert normalized_edit_distance("abc", "xyz") == 1.0

    def test_insertion_and_deletion(self):
        assert normalized_edit_distance("abcd", "abd") == pytest.approx(1 / 4)
        assert normalized_edit_distance("abd", "abcd") == pytest.approx(1 / 4)


@pytest.mark.unit
class TestDraftEditSignals:
    def test_as_is_is_accepted(self):
        out = draft_edit_signals("Верну деньги", "Верну   деньги", trace_id="t1", at=5.0)
        assert [s.name for s in out] == [SIG_DRAFT_ACCEPTED]
        assert out[0].trace_id == "t1" and out[0].at == 5.0 and out[0].strength == 1.0

    def test_edit_strength_is_distance(self):
        out = draft_edit_signals("abcdefghij", "abcdefgxyz", trace_id="t1", at=5.0)
        assert [s.name for s in out] == [SIG_DRAFT_EDIT]
        assert out[0].strength == pytest.approx(0.3)
        assert out[0].detail == "distance=0.300"

    def test_threshold_is_inclusive(self):
        draft = "a" * 20
        final = "a" * 19 + "b"  # 1 правка из 20 = 0,05
        out = draft_edit_signals(draft, final, trace_id="t", at=1.0, accept_below=0.05)
        assert [s.name for s in out] == [SIG_DRAFT_ACCEPTED]
        out = draft_edit_signals(draft, final, trace_id="t", at=1.0, accept_below=0.049)
        assert [s.name for s in out] == [SIG_DRAFT_EDIT]

    def test_empty_draft_gives_nothing(self):
        assert draft_edit_signals("  ", "Ответ оператора", trace_id="t", at=1.0) == []

    def test_empty_final_is_full_rewrite(self):
        out = draft_edit_signals("Черновик", "", trace_id="t", at=1.0)
        assert out[0].name == SIG_DRAFT_EDIT and out[0].strength == 1.0


@pytest.mark.unit
class TestExtractReformulation:
    def test_reformulation_points_to_previous_trace(self):
        s = sess([
            ev(EVT_USER_MESSAGE, 100, "t1", "как вернуть товар"),
            ev(EVT_ASSISTANT_ANSWER, 105, "t1", "ответ"),
            ev(EVT_USER_MESSAGE, 160, "t2", "как вернуть оплаченный товар"),
            ev(EVT_ASSISTANT_ANSWER, 165, "t2", "ответ 2"),
        ])
        out = extractor().extract(s)
        assert names(out) == [SIG_REFORMULATION]
        assert out[0].trace_id == "t1"
        assert out[0].at == 160
        assert out[0].detail == "t2"

    def test_detector_sees_event_time_not_wall_clock(self):
        # окно детектора 300 с: между сообщениями 400 с по времени событий
        s = sess([
            ev(EVT_USER_MESSAGE, 100, "t1", "как вернуть товар"),
            ev(EVT_ASSISTANT_ANSWER, 105, "t1", "ответ"),
            ev(EVT_USER_MESSAGE, 500, "t2", "как вернуть товар"),
            ev(EVT_ASSISTANT_ANSWER, 505, "t2", "ответ"),
        ])
        assert SIG_REFORMULATION not in names(extractor().extract(s))
        # ровно на границе окна — переформулировка
        s = sess([
            ev(EVT_USER_MESSAGE, 100, "t1", "как вернуть товар"),
            ev(EVT_ASSISTANT_ANSWER, 105, "t1", "ответ"),
            ev(EVT_USER_MESSAGE, 400, "t2", "как вернуть товар"),
            ev(EVT_ASSISTANT_ANSWER, 405, "t2", "ответ"),
        ])
        assert SIG_REFORMULATION in names(extractor().extract(s))

    def test_different_questions_are_not_reformulations(self):
        s = sess([
            ev(EVT_USER_MESSAGE, 100, "t1", "как вернуть товар"),
            ev(EVT_ASSISTANT_ANSWER, 105, "t1", "ответ"),
            ev(EVT_USER_MESSAGE, 160, "t2", "где найти договор"),
            ev(EVT_ASSISTANT_ANSWER, 165, "t2", "ответ"),
        ])
        assert names(extractor().extract(s)) == []

    def test_chain_of_reformulations_gives_two_signals(self):
        s = sess([
            ev(EVT_USER_MESSAGE, 100, "t1", "как вернуть товар"),
            ev(EVT_ASSISTANT_ANSWER, 101, "t1", "a"),
            ev(EVT_USER_MESSAGE, 150, "t2", "как вернуть товар быстро"),
            ev(EVT_ASSISTANT_ANSWER, 151, "t2", "b"),
            ev(EVT_USER_MESSAGE, 200, "t3", "как вернуть товар быстро пожалуйста"),
            ev(EVT_ASSISTANT_ANSWER, 201, "t3", "c"),
        ])
        out = extractor().extract(s)
        assert [(x.name, x.trace_id) for x in out] == [(SIG_REFORMULATION, "t1"), (SIG_REFORMULATION, "t2")]

    def test_missing_trace_id_gets_synthetic_request_id(self):
        factory = Factory()
        s = sess([
            ev(EVT_USER_MESSAGE, 100, "", "как вернуть товар"),
            ev(EVT_USER_MESSAGE, 120, "", "как вернуть товар"),
        ], sid="sX")
        out = extractor(factory).extract(s)
        assert factory.created[0].seen_ids == ["sX#0", "sX#1"]
        (reform,) = [x for x in out if x.name == SIG_REFORMULATION]
        assert reform.trace_id == "sX#0"

    def test_fresh_detector_per_session(self):
        factory = Factory()
        ex = extractor(factory)
        first = sess([ev(EVT_USER_MESSAGE, 100, "t1", "как вернуть товар")], sid="a")
        second = sess([ev(EVT_USER_MESSAGE, 110, "t2", "как вернуть товар")], sid="b")
        ex.extract(first)
        out = ex.extract(second)
        assert len(factory.created) == 2
        assert SIG_REFORMULATION not in names(out)

    def test_detector_failure_does_not_break_other_signals(self):
        s = sess([
            ev(EVT_USER_MESSAGE, 100, "t1", "вопрос"),
            ev(EVT_ASSISTANT_ANSWER, 101, "t1", "ответ"),
            ev(EVT_COPY, 110, "t1"),
            ev(EVT_USER_MESSAGE, 120, "t2", "вопрос ещё раз"),
            ev(EVT_ASSISTANT_ANSWER, 121, "t2", "ответ"),
        ])
        out = extractor(Factory(BrokenDetector)).extract(s)
        assert names(out) == [SIG_COPY]


@pytest.mark.unit
class TestExtractBehaviour:
    def answered(self, *extra):
        return sess([
            ev(EVT_USER_MESSAGE, 100, "t1", "где мой заказ"),
            ev(EVT_ASSISTANT_ANSWER, 101, "t1", "Заказ в пути"),
            *extra,
        ])

    def test_copy_counted_once_per_trace(self):
        out = extractor().extract(self.answered(ev(EVT_COPY, 110, "t1"), ev(EVT_COPY, 112, "t1")))
        assert names(out) == [SIG_COPY]
        assert out[0].trace_id == "t1" and out[0].at == 110

    def test_copy_takes_last_answer_trace_if_event_has_none(self):
        out = extractor().extract(self.answered(ev(EVT_COPY, 110)))
        assert out[0].trace_id == "t1"

    def test_copy_of_different_traces_counted_separately(self):
        s = sess([
            ev(EVT_USER_MESSAGE, 100, "t1", "один вопрос"),
            ev(EVT_ASSISTANT_ANSWER, 101, "t1", "a"),
            ev(EVT_COPY, 102, "t1"),
            ev(EVT_USER_MESSAGE, 900, "t2", "совсем другое дело"),
            ev(EVT_ASSISTANT_ANSWER, 901, "t2", "b"),
            ev(EVT_COPY, 902, "t2"),
        ])
        assert [(x.name, x.trace_id) for x in extractor().extract(s)] == [(SIG_COPY, "t1"), (SIG_COPY, "t2")]

    def test_copy_without_answer_is_ignored(self):
        s = sess([ev(EVT_USER_MESSAGE, 100, "t1", "вопрос"), ev(EVT_COPY, 101, "t1")])
        assert SIG_COPY not in names(extractor().extract(s))

    def test_source_click(self):
        out = extractor().extract(self.answered(ev(EVT_SOURCE_CLICK, 110, "t1"), ev(EVT_SOURCE_CLICK, 111, "t1")))
        assert names(out) == [SIG_SOURCE_CLICK]

    def test_escalation_after_answer(self):
        out = extractor().extract(self.answered(ev(EVT_HANDOFF, 150)))
        assert names(out) == [SIG_ESCALATION]
        assert out[0].trace_id == "t1" and out[0].at == 150

    def test_escalation_counted_once_per_session(self):
        out = extractor().extract(self.answered(ev(EVT_HANDOFF, 150), ev(EVT_HANDOFF, 160)))
        assert names(out).count(SIG_ESCALATION) == 1

    def test_handoff_before_any_answer_is_not_a_signal(self):
        s = sess([ev(EVT_USER_MESSAGE, 100, "t1", "соедините с оператором"), ev(EVT_HANDOFF, 101)])
        out = extractor().extract(s)
        assert names(out) == []

    def test_operator_edit_distance(self):
        s = sess([
            ev(EVT_USER_MESSAGE, 100, "t1", "жалоба на доставку"),
            ev(EVT_ASSISTANT_ANSWER, 101, "t1", "abcdefghij"),
            ev(EVT_OPERATOR_SENT, 200, "", "abcdefgxyz"),
        ])
        out = extractor().extract(s)
        assert names(out) == [SIG_DRAFT_EDIT]
        assert out[0].strength == pytest.approx(0.3)
        assert out[0].trace_id == "t1" and out[0].at == 200

    def test_operator_sent_as_is(self):
        s = sess([
            ev(EVT_USER_MESSAGE, 100, "t1", "вопрос"),
            ev(EVT_ASSISTANT_ANSWER, 101, "t1", "Ваш возврат оформлен."),
            ev(EVT_OPERATOR_SENT, 200, "", "Ваш возврат  оформлен."),
        ])
        assert names(extractor().extract(s)) == [SIG_DRAFT_ACCEPTED]

    def test_operator_threshold_comes_from_config(self):
        s = sess([
            ev(EVT_USER_MESSAGE, 100, "t1", "вопрос"),
            ev(EVT_ASSISTANT_ANSWER, 101, "t1", "abcdefghij"),
            ev(EVT_OPERATOR_SENT, 200, "", "abcdefghix"),
        ])
        assert names(extractor().extract(s)) == [SIG_DRAFT_EDIT]
        cfg = ExtractorConfig(draft_accept_below=0.1)
        assert names(extractor(config=cfg).extract(s)) == [SIG_DRAFT_ACCEPTED]

    def test_operator_sent_without_draft_is_ignored(self):
        s = sess([ev(EVT_USER_MESSAGE, 100, "t1", "вопрос"), ev(EVT_OPERATOR_SENT, 200, "", "Ответ")])
        assert [n for n in names(extractor().extract(s)) if n.startswith("draft")] == []

    def test_output_sorted_by_time_then_name(self):
        s = self.answered(ev(EVT_SOURCE_CLICK, 120, "t1"), ev(EVT_COPY, 120, "t1"), ev(EVT_HANDOFF, 110))
        out = extractor().extract(s)
        assert [(x.at, x.name) for x in out] == [(110, SIG_ESCALATION), (120, SIG_COPY), (120, SIG_SOURCE_CLICK)]


@pytest.mark.unit
class TestAbandoned:
    def test_explicit_end_after_unanswered_question(self):
        s = sess([
            ev(EVT_USER_MESSAGE, 100, "t1", "вопрос"),
            ev(EVT_ASSISTANT_ANSWER, 101, "t1", "ответ"),
            ev(EVT_USER_MESSAGE, 200, "t2", "совсем про другое"),
            ev(EVT_SESSION_END, 230),
        ])
        out = extractor(now=231.0).extract(s)
        assert names(out) == [SIG_ABANDONED]
        assert out[0].trace_id == "t2" and out[0].at == 230

    def test_answered_question_is_not_abandoned(self):
        s = sess([
            ev(EVT_USER_MESSAGE, 100, "t1", "вопрос"),
            ev(EVT_ASSISTANT_ANSWER, 101, "t1", "ответ"),
            ev(EVT_SESSION_END, 130),
        ])
        assert names(extractor().extract(s)) == []

    def test_open_session_is_not_abandoned_yet(self):
        s = sess([ev(EVT_USER_MESSAGE, 100, "t1", "вопрос")])
        assert names(extractor(now=100 + 1799).extract(s)) == []

    def test_idle_timeout_closes_session(self):
        s = sess([ev(EVT_USER_MESSAGE, 100, "t1", "вопрос")])
        out = extractor(now=100 + 1800).extract(s)  # ровно на границе — уже закрыта
        assert names(out) == [SIG_ABANDONED]
        assert out[0].at == 100

    def test_idle_timeout_from_config(self):
        s = sess([ev(EVT_USER_MESSAGE, 100, "t1", "вопрос")])
        cfg = ExtractorConfig(idle_timeout_s=60.0)
        assert names(extractor(config=cfg, now=160).extract(s)) == [SIG_ABANDONED]

    def test_handoff_after_question_is_not_abandonment(self):
        s = sess([ev(EVT_USER_MESSAGE, 100, "t1", "вопрос"), ev(EVT_HANDOFF, 110), ev(EVT_SESSION_END, 120)])
        assert SIG_ABANDONED not in names(extractor().extract(s))

    def test_reformulation_then_leaving_gives_both_signals(self):
        s = sess([
            ev(EVT_USER_MESSAGE, 100, "t1", "как вернуть товар"),
            ev(EVT_ASSISTANT_ANSWER, 101, "t1", "ответ"),
            ev(EVT_USER_MESSAGE, 150, "t2", "как вернуть товар"),
            ev(EVT_SESSION_END, 200),
        ])
        assert names(extractor().extract(s)) == [SIG_REFORMULATION, SIG_ABANDONED]


@pytest.mark.unit
class TestRepeatContacts:
    DAY = 24 * 3600.0

    def session(self, sid, start, topic="refund", user="u1", length=60.0):
        return Session(
            sid,
            user,
            (ev(EVT_USER_MESSAGE, start, f"t-{sid}", "вопрос"), ev(EVT_SESSION_END, start + length)),
            topic=topic,
        )

    def test_signal_goes_to_previous_session(self):
        a, b = self.session("a", 1000), self.session("b", 1000 + self.DAY)
        out = find_repeat_contacts([a, b])
        assert set(out) == {"a"}
        (s,) = out["a"]
        assert s.name == SIG_REPEAT_CONTACT
        assert s.at == b.started_at and s.detail == "b" and s.trace_id == "t-a"

    def test_chain(self):
        sessions = [self.session("c", 1000 + 4 * self.DAY), self.session("a", 1000), self.session("b", 1000 + 2 * self.DAY)]
        out = find_repeat_contacts(sessions)
        assert set(out) == {"a", "b"}

    def test_window_boundary_inclusive(self):
        a = self.session("a", 0, length=100.0)
        inside = self.session("b", 100.0 + 7 * self.DAY)
        outside = self.session("c", 100.0 + 7 * self.DAY + 1)
        assert "a" in find_repeat_contacts([a, inside])
        assert find_repeat_contacts([a, outside]) == {}

    def test_other_user_or_topic_is_not_a_repeat(self):
        a = self.session("a", 1000)
        assert find_repeat_contacts([a, self.session("b", 5000, user="u2")]) == {}
        assert find_repeat_contacts([a, self.session("c", 5000, topic="tariff")]) == {}

    def test_sessions_without_topic_are_skipped(self):
        assert find_repeat_contacts([self.session("a", 1000, topic=""), self.session("b", 5000, topic="")]) == {}

    def test_overlapping_sessions_are_not_repeats(self):
        a = self.session("a", 1000, length=500.0)
        b = self.session("b", 1200)  # началась до окончания a
        assert find_repeat_contacts([a, b]) == {}

    def test_custom_window_and_validation(self):
        a, b = self.session("a", 0), self.session("b", 10_000)
        assert find_repeat_contacts([a, b], window_s=3600) == {}
        assert "a" in find_repeat_contacts([a, b], window_s=20_000)
        with pytest.raises(ValueError):
            find_repeat_contacts([a, b], window_s=0)


# ------------------------------------------------------------------------------------------
# Задание 2: оценка исхода сессии и калибровка весов
# ------------------------------------------------------------------------------------------


@pytest.mark.unit
class TestCollectExplicit:
    def test_ratings_become_signals(self):
        lookup = FakeLookup([fb("t1", RATING_UP, at=10.0, event_id="e1"), fb("t2", RATING_DOWN, at=20.0, event_id="e2")])
        out = collect_explicit(lookup, ["t1", "t2", "t3"])
        assert [(s.name, s.trace_id, s.at, s.detail) for s in out] == [
            (SIG_EXPLICIT_UP, "t1", 10.0, "e1"),
            (SIG_EXPLICIT_DOWN, "t2", 20.0, "e2"),
        ]

    def test_duplicate_traces_queried_once(self):
        lookup = FakeLookup([fb("t1", RATING_UP)])
        out = collect_explicit(lookup, ["t1", "t1", "t1"])
        assert len(out) == 1
        assert lookup.calls == ["t1"]

    def test_unknown_rating_is_skipped(self):
        lookup = FakeLookup([fb("t1", "meh")])
        assert collect_explicit(lookup, ["t1"]) == []


@pytest.mark.unit
class TestAggregateFeatures:
    def test_sum_with_default_cap(self):
        feats = aggregate_features([sig(SIG_REFORMULATION), sig(SIG_REFORMULATION), sig(SIG_COPY)])
        assert feats == {SIG_REFORMULATION: 1.0, SIG_COPY: 1.0}

    def test_custom_cap_and_strengths(self):
        sigs = [sig(SIG_REFORMULATION)] * 4
        assert aggregate_features(sigs, {SIG_REFORMULATION: 3.0}) == {SIG_REFORMULATION: 3.0}
        assert aggregate_features([sig(SIG_REFORMULATION)] * 2, {SIG_REFORMULATION: 3.0}) == {SIG_REFORMULATION: 2.0}
        edit = aggregate_features([sig(SIG_DRAFT_EDIT, strength=0.3), sig(SIG_DRAFT_EDIT, strength=0.4)])
        assert edit[SIG_DRAFT_EDIT] == pytest.approx(0.7)

    def test_keys_follow_signal_names_order_and_skip_absent(self):
        feats = aggregate_features([sig(SIG_ESCALATION), sig(SIG_COPY), sig(SIG_ABANDONED)])
        assert list(feats) == [n for n in SIGNAL_NAMES if n in feats]
        assert SIG_REFORMULATION not in feats

    def test_empty(self):
        assert aggregate_features([]) == {}


@pytest.mark.unit
class TestOutcomeScorer:
    def score(self, *signals, scorer=None):
        return (scorer or OutcomeScorer()).score("s1", ["t1"], list(signals))

    def test_copy_means_resolved(self):
        out = self.score(sig(SIG_COPY))
        assert out.label == LABEL_RESOLVED
        assert out.p_resolved == pytest.approx(sigmoid(DEFAULT_WEIGHTS.bias + DEFAULT_WEIGHTS.weights[SIG_COPY]))

    def test_story_session_two_reformulations_and_abandoned(self):
        out = self.score(sig(SIG_REFORMULATION, 1), sig(SIG_REFORMULATION, 2), sig(SIG_ABANDONED, 3))
        assert out.label == LABEL_UNRESOLVED
        w = DEFAULT_WEIGHTS.weights
        logit = DEFAULT_WEIGHTS.bias + 2 * w[SIG_REFORMULATION] + w[SIG_ABANDONED]
        assert out.p_resolved == pytest.approx(sigmoid(logit))

    def test_conflicting_signals_are_uncertain(self):
        out = self.score(sig(SIG_COPY, 1), sig(SIG_ESCALATION, 2))
        assert out.label == LABEL_UNCERTAIN

    def test_silence_is_not_success(self):
        out = self.score()
        assert out.label == LABEL_UNCERTAIN
        assert out.p_resolved == pytest.approx(sigmoid(DEFAULT_WEIGHTS.bias))
        assert out.contributions == ()

    def test_min_signals_counts_pieces_not_names(self):
        scorer = OutcomeScorer(config=OutcomeConfig(min_signals=2))
        assert self.score(sig(SIG_COPY), scorer=scorer).label == LABEL_UNCERTAIN
        assert self.score(sig(SIG_COPY), sig(SIG_COPY, 2), scorer=scorer).label == LABEL_RESOLVED

    def test_reformulation_cap(self):
        three = self.score(*[sig(SIG_REFORMULATION, i) for i in range(3)])
        ten = self.score(*[sig(SIG_REFORMULATION, i) for i in range(10)])
        assert three.p_resolved == pytest.approx(ten.p_resolved)

    def test_draft_edit_scales_with_distance(self):
        small = self.score(sig(SIG_DRAFT_EDIT, strength=0.1))
        large = self.score(sig(SIG_DRAFT_EDIT, strength=0.8))
        assert large.p_resolved < small.p_resolved
        assert large.label == LABEL_UNRESOLVED

    def test_contributions_in_signal_order_with_weights(self):
        out = self.score(sig(SIG_ESCALATION, 1), sig(SIG_COPY, 2))
        assert [c.name for c in out.contributions] == [SIG_COPY, SIG_ESCALATION]
        copy = out.contributions[0]
        assert copy.value == 1.0 and copy.weight == DEFAULT_WEIGHTS.weights[SIG_COPY]
        assert copy.logit == pytest.approx(DEFAULT_WEIGHTS.weights[SIG_COPY])
        assert out.explanation[0].startswith(SIG_ESCALATION)

    def test_signals_and_traces_are_stored_sorted(self):
        out = OutcomeScorer().score("s9", ["a", "b"], [sig(SIG_COPY, 5), sig(SIG_ABANDONED, 1)])
        assert out.session_id == "s9" and out.trace_ids == ("a", "b")
        assert [s.name for s in out.signals] == [SIG_ABANDONED, SIG_COPY]

    def test_signal_without_weight_contributes_nothing(self):
        weights = SignalWeights(bias=0.0, weights={SIG_COPY: 1.0})
        out = self.score(sig(SIG_COPY), sig(SIG_ESCALATION, 2), scorer=OutcomeScorer(weights))
        assert [c.name for c in out.contributions] == [SIG_COPY, SIG_ESCALATION]
        assert out.contributions[1].weight == 0.0
        assert out.p_resolved == pytest.approx(sigmoid(1.0))

    def test_thresholds(self):
        cfg = OutcomeConfig(resolved_at=0.5, unresolved_below=0.5, min_signals=1)
        zero = OutcomeScorer(SignalWeights(bias=0.0, weights={SIG_COPY: 0.0}), cfg)
        assert self.score(sig(SIG_COPY), scorer=zero).label == LABEL_RESOLVED  # p == 0.5, граница включена
        below = OutcomeScorer(SignalWeights(bias=-0.01, weights={SIG_COPY: 0.0}), cfg)
        assert self.score(sig(SIG_COPY), scorer=below).label == LABEL_UNRESOLVED
        mid = OutcomeScorer(
            SignalWeights(bias=0.0, weights={SIG_COPY: 0.0}), OutcomeConfig(resolved_at=0.8, unresolved_below=0.5)
        )
        assert self.score(sig(SIG_COPY), scorer=mid).label == LABEL_UNCERTAIN  # p == 0.5, а нижняя граница строгая

    def test_to_dict_is_json_serializable(self):
        out = self.score(sig(SIG_COPY, 1), sig(SIG_REFORMULATION, 2))
        data = json.loads(json.dumps(out.to_dict()))
        assert data["session_id"] == "s1" and data["label"] == out.label
        assert {c["name"] for c in data["contributions"]} == {SIG_COPY, SIG_REFORMULATION}

    def test_config_validation(self):
        with pytest.raises(ValueError):
            OutcomeConfig(resolved_at=0.3, unresolved_below=0.5)


@pytest.mark.unit
class TestEvaluateSession:
    def base_session(self):
        return sess([
            ev(EVT_USER_MESSAGE, 100, "t1", "как вернуть товар"),
            ev(EVT_ASSISTANT_ANSWER, 101, "t1", "ответ"),
            ev(EVT_USER_MESSAGE, 150, "t2", "как вернуть товар быстро"),
            ev(EVT_ASSISTANT_ANSWER, 151, "t2", "ответ 2"),
            ev(EVT_HANDOFF, 200),
            ev(EVT_SESSION_END, 260),
        ])

    def test_story_session_is_unresolved(self):
        out = evaluate_session(self.base_session(), extractor(), OutcomeScorer())
        assert [s.name for s in out.signals] == [SIG_REFORMULATION, SIG_ESCALATION]
        assert out.label == LABEL_UNRESOLVED
        assert out.trace_ids == ("t1", "t2")
        assert out.session_id == "s1"

    def test_explicit_feedback_is_merged_by_trace(self):
        s = sess([
            ev(EVT_USER_MESSAGE, 100, "t1", "вопрос"),
            ev(EVT_ASSISTANT_ANSWER, 101, "t1", "ответ"),
            ev(EVT_SESSION_END, 120),
        ])
        lookup = FakeLookup([fb("t1", RATING_DOWN)])
        out = evaluate_session(s, extractor(), OutcomeScorer(), feedback=lookup)
        assert [x.name for x in out.signals] == [SIG_EXPLICIT_DOWN]
        assert out.label == LABEL_UNRESOLVED
        up = evaluate_session(s, extractor(), OutcomeScorer(), feedback=FakeLookup([fb("t1", RATING_UP)]))
        assert up.label == LABEL_RESOLVED

    def test_extra_signals_are_included(self):
        s = sess([ev(EVT_USER_MESSAGE, 100, "t1", "вопрос"), ev(EVT_ASSISTANT_ANSWER, 101, "t1", "ответ"), ev(EVT_SESSION_END, 120)])
        extra = [ImplicitSignal(SIG_REPEAT_CONTACT, 5000.0, "t1")]
        out = evaluate_session(s, extractor(), OutcomeScorer(), extra_signals=extra)
        assert [x.name for x in out.signals] == [SIG_REPEAT_CONTACT]

    def test_store_failure_does_not_break_evaluation(self):
        out = evaluate_session(self.base_session(), extractor(), OutcomeScorer(), feedback=FakeLookup(fail=True))
        assert out.label == LABEL_UNRESOLVED
        assert SIG_EXPLICIT_UP not in [x.name for x in out.signals]

    def test_repeat_contact_flow(self):
        a = Session("a", "u1", (ev(EVT_USER_MESSAGE, 100, "ta", "вопрос"), ev(EVT_ASSISTANT_ANSWER, 101, "ta", "ответ"), ev(EVT_SESSION_END, 130)), topic="refund")
        b = Session("b", "u1", (ev(EVT_USER_MESSAGE, 90_000, "tb", "вопрос"), ev(EVT_SESSION_END, 90_100)), topic="refund")
        repeats = find_repeat_contacts([a, b])
        out = evaluate_session(a, extractor(), OutcomeScorer(), extra_signals=repeats.get("a", ()))
        assert [x.name for x in out.signals] == [SIG_REPEAT_CONTACT]
        assert out.label == LABEL_UNRESOLVED


@pytest.mark.unit
class TestSignalRates:
    def outcome(self, *names_):
        return OutcomeScorer().score("s", [], [sig(n, i) for i, n in enumerate(names_)])

    def test_share_of_sessions(self):
        outs = [self.outcome(SIG_COPY), self.outcome(SIG_REFORMULATION, SIG_REFORMULATION, SIG_REFORMULATION), self.outcome(), self.outcome(SIG_COPY, SIG_ESCALATION)]
        rates = signal_rates(outs)
        assert set(rates) == set(SIGNAL_NAMES)
        assert rates[SIG_COPY] == 0.5
        assert rates[SIG_REFORMULATION] == 0.25  # три сигнала в одной сессии — одна сессия
        assert rates[SIG_ESCALATION] == 0.25
        assert rates[SIG_ABANDONED] == 0.0

    def test_empty(self):
        assert signal_rates([]) == {n: 0.0 for n in SIGNAL_NAMES}

    def test_story_threefold_growth_is_visible(self):
        before = [self.outcome(SIG_REFORMULATION) if i < 5 else self.outcome(SIG_COPY) for i in range(100)]
        after = [self.outcome(SIG_REFORMULATION) if i < 15 else self.outcome(SIG_COPY) for i in range(100)]
        ratio = signal_rates(after)[SIG_REFORMULATION] / signal_rates(before)[SIG_REFORMULATION]
        assert ratio == pytest.approx(3.0)


def synthetic_samples(n=240, seed=11):
    """Размеченные сессии из «истинной» модели: копирование помогает, остальное вредит."""
    rng = random.Random(seed)
    true_bias = 0.8
    true = {SIG_COPY: 1.6, SIG_REFORMULATION: -1.1, SIG_ESCALATION: -2.0, SIG_ABANDONED: -1.0}
    samples = []
    for _ in range(n):
        signals = []
        if rng.random() < 0.35:
            signals.append(sig(SIG_COPY, 1))
        for k in range(rng.choice([0, 0, 1, 2])):
            signals.append(sig(SIG_REFORMULATION, 2 + k))
        if rng.random() < 0.15:
            signals.append(sig(SIG_ESCALATION, 10))
        if rng.random() < 0.15:
            signals.append(sig(SIG_ABANDONED, 11))
        logit = true_bias + sum(true.get(s.name, 0.0) for s in signals)
        resolved = rng.random() < sigmoid(logit)
        samples.append(LabeledSession(tuple(signals), resolved))
    return samples


@pytest.mark.unit
class TestFitWeights:
    def test_learns_direction_of_signals(self):
        w = fit_weights(synthetic_samples(), caps={SIG_REFORMULATION: 3.0})
        assert w.weights[SIG_COPY] > 0.5
        assert w.weights[SIG_REFORMULATION] < -0.3
        assert w.weights[SIG_ESCALATION] < -0.5
        assert w.weights[SIG_ABANDONED] < -0.3
        assert w.caps == {SIG_REFORMULATION: 3.0}
        assert set(w.weights) == {SIG_COPY, SIG_REFORMULATION, SIG_ESCALATION, SIG_ABANDONED}

    def test_beats_constant_prediction(self):
        samples = synthetic_samples()
        w = fit_weights(samples, caps={SIG_REFORMULATION: 3.0})
        scorer = OutcomeScorer(w)
        probs = [scorer.score("s", [], s.signals).p_resolved for s in samples]
        labels = [s.resolved for s in samples]
        prior = sum(labels) / len(labels)
        assert brier_score(probs, labels) < brier_score([prior] * len(labels), labels) - 0.02

    @pytest.mark.parametrize("l2", [0.0, 1.0, 20.0])
    def test_reaches_the_minimum_of_regularized_loss(self, l2):
        samples = synthetic_samples()
        w = fit_weights(samples, caps={SIG_REFORMULATION: 3.0}, l2=l2, epochs=6000)
        best = regularized_loss(samples, w, l2)
        for name in w.weights:
            for delta in (-0.05, 0.05):
                moved = dict(w.weights)
                moved[name] += delta
                other = SignalWeights(w.bias, moved, w.caps)
                assert regularized_loss(samples, other, l2) >= best - 1e-6, (name, delta)
        for delta in (-0.05, 0.05):
            other = SignalWeights(w.bias + delta, w.weights, w.caps)
            assert regularized_loss(samples, other, l2) >= best - 1e-6, ("bias", delta)

    def test_stronger_l2_shrinks_weights(self):
        samples = synthetic_samples()
        free = fit_weights(samples, l2=0.0)
        shrunk = fit_weights(samples, l2=200.0)
        norm = lambda w: math.sqrt(sum(v * v for v in w.weights.values()))
        assert norm(shrunk) < 0.6 * norm(free)

    def test_names_restrict_features(self):
        w = fit_weights(synthetic_samples(), names=[SIG_COPY])
        assert list(w.weights) == [SIG_COPY]

    def test_deterministic(self):
        samples = synthetic_samples()
        a = fit_weights(samples)
        b = fit_weights(samples)
        assert a.bias == b.bias and dict(a.weights) == dict(b.weights)

    def test_fitted_weights_are_usable_by_scorer(self):
        w = fit_weights(synthetic_samples(), caps={SIG_REFORMULATION: 3.0})
        scorer = OutcomeScorer(w)
        assert scorer.score("s", [], [sig(SIG_COPY)]).p_resolved > scorer.score("s", [], [sig(SIG_ESCALATION)]).p_resolved

    def test_validation(self):
        samples = synthetic_samples()
        with pytest.raises(ValueError):
            fit_weights([])
        with pytest.raises(ValueError):
            fit_weights([s for s in samples if s.resolved])
        with pytest.raises(ValueError):
            fit_weights(samples, l2=-1.0)
        with pytest.raises(ValueError):
            fit_weights(samples, lr=0.0)
        with pytest.raises(ValueError):
            fit_weights(samples, epochs=0)


@pytest.mark.integration
class TestWithCourseModules:
    def test_real_reformulation_detector(self):
        from app.routing.feedback import ReformulationDetector

        def embed(text):
            vocab = ["вернуть", "товар", "оплата", "договор", "доставка", "срок"]
            words = text.lower().split()
            return [float(words.count(w)) + 0.01 for w in vocab]

        factory = lambda clock: ReformulationDetector(embed, window_s=300.0, similarity=0.9, clock=clock)
        probe = factory(lambda: 0.0)
        probe.observe("u", "r1", "вернуть товар")
        if probe.observe("u", "r2", "вернуть товар") is None:
            pytest.skip("ReformulationDetector — скелет: сначала задание 7.1 курса 5")
        s = sess([
            ev(EVT_USER_MESSAGE, 100, "t1", "вернуть товар"),
            ev(EVT_ASSISTANT_ANSWER, 101, "t1", "ответ"),
            ev(EVT_USER_MESSAGE, 150, "t2", "вернуть товар срок"),
        ])
        out = SignalExtractor(factory, clock=lambda: NOW).extract(s)
        assert SIG_REFORMULATION in names(out)

    def test_real_feedback_store(self):
        pytest.skip("Нужно задание 8.1 (FeedbackStore.for_trace) — запустите вручную")
