import datetime
import math

import pytest

from app.routing.capabilities import (
    CODE_TASKS,
    DEFAULT_CAPABILITIES_PATH,
    NO_MODEL,
    TASKS,
    CapabilityError,
    CapabilityMatrix,
    ModelCapabilities,
    ModelRouter,
    RankedModel,
    Requirements,
    Selection,
    detect_language,
    detect_task,
    filter_models,
    load_matrix,
    low_confidence,
    matrix_from_dict,
    rank_models,
    requirements_from,
    route_change_share,
    select_model,
    stale_models,
    violations,
)
from app.routing.cost import UnknownModelError
from app.routing.router import RouteDecision, RouteRequest, Router


def make_spec(name="m", **changes):
    values = dict(
        name=name,
        scores={task: 0.9 for task in TASKS},
        languages={"ru": 0.9, "en": 0.9},
        modalities=frozenset({"text"}),
        json_mode=True,
        reasoning_level=2,
        max_context=32000,
        max_output=4096,
        personal_data_allowed=True,
        chars_per_token=3.0,
        input_per_mtok=1000.0,
        output_per_mtok=2000.0,
        evaluated_at="2026-11-16",
        samples={task: 100 for task in TASKS},
    )
    values.update(changes)
    return ModelCapabilities(**values)


def raw_model(**changes):
    values = {
        "scores": {task: 0.9 for task in TASKS},
        "languages": {"ru": 0.9, "en": 0.9},
        "modalities": ["text"],
        "json_mode": True,
        "reasoning_level": 1,
        "max_context": 32000,
        "max_output": 4096,
        "personal_data_allowed": True,
        "chars_per_token": 3.0,
        "price": {"input_per_mtok": 1000, "output_per_mtok": 2000},
        "evaluated_at": "2026-11-16",
        "samples": {"qa": 100},
    }
    values.update(changes)
    return values


def req(task="qa", **changes):
    values = dict(language="ru", input_chars=0, max_output_tokens=0)
    values.update(changes)
    return Requirements(task=task, **values)


class FixedRouter(Router):
    """Базовый маршрутизатор-заглушка: не зависит от предыдущих уроков."""

    def __init__(self, decision):
        self.decision = decision

    def route(self, request):
        return self.decision


def decision(model="strong-default", request_class="complex", tool=None, reason="class"):
    return RouteDecision(model=model, request_class=request_class, tool=tool, fallback_model=None, reason=reason)


def router_for(request_class="complex", tool=None, reason="class", **kwargs):
    base = FixedRouter(decision(request_class=request_class, tool=tool, reason=reason))
    return ModelRouter(base, **kwargs)


# ---------------------------------------------------------------------------
# Задание 1: паспорт возможностей, матрица, ограничения и ранжирование
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestModelCapabilities:
    def test_valid_spec(self):
        spec = make_spec()
        assert spec.name == "m" and spec.json_mode is True and spec.scores["code"] == 0.9

    @pytest.mark.parametrize("changes", [
        {"name": ""},
        {"scores": {"qa": 0.9}},
        {"scores": {**{t: 0.9 for t in TASKS}, "code": 1.2}},
        {"scores": {**{t: 0.9 for t in TASKS}, "code": -0.1}},
        {"scores": {**{t: 0.9 for t in TASKS}, "code": True}},
        {"languages": {}},
        {"languages": {"de": 0.9}},
        {"languages": {"ru": 1.5}},
        {"modalities": frozenset({"image"})},
        {"modalities": frozenset({"text", "audio"})},
        {"json_mode": "yes"},
        {"personal_data_allowed": 1},
        {"reasoning_level": 3},
        {"reasoning_level": True},
        {"max_context": 0},
        {"max_output": 0},
        {"max_output": 40000},
        {"chars_per_token": 0},
        {"input_per_mtok": -1},
        {"output_per_mtok": -1},
        {"evaluated_at": "16.11.2026"},
        {"samples": {"qa": 0}},
        {"samples": {"poetry": 10}},
    ])
    def test_invalid_fields(self, changes):
        with pytest.raises(CapabilityError):
            make_spec(**changes)

    def test_capability_error_is_value_error(self):
        assert issubclass(CapabilityError, ValueError)

    @pytest.mark.parametrize("chars,expected", [(0, 0), (1, 1), (9, 3), (10, 4), (3000, 1000)])
    def test_estimate_tokens_rounds_up(self, chars, expected):
        assert make_spec(chars_per_token=3.0).estimate_tokens(chars) == expected

    def test_estimate_tokens_negative(self):
        with pytest.raises(ValueError):
            make_spec().estimate_tokens(-1)

    def test_fits_uses_margin_and_output(self):
        spec = make_spec(max_context=1000, max_output=200, chars_per_token=2.0)
        assert spec.fits(1000, 100)           # 550 + 100 <= 1000
        assert not spec.fits(1700, 100)       # с запасом 10% это уже 935 + 100 > 1000
        assert not spec.fits(100, 300)        # ответ длиннее max_output
        assert spec.fits(0, 200)

    def test_fits_depends_on_tokenizer(self):
        text = 2200
        dense = make_spec(max_context=1000, max_output=200, chars_per_token=2.4)
        sparse = make_spec(max_context=1000, max_output=200, chars_per_token=3.8)
        assert not dense.fits(text, 100)
        assert sparse.fits(text, 100)


@pytest.mark.unit
class TestCapabilityMatrix:
    def test_order_and_lookup(self):
        matrix = CapabilityMatrix([make_spec("b"), make_spec("a")])
        assert matrix.names() == ["b", "a"]
        assert [spec.name for spec in matrix] == ["b", "a"]
        assert len(matrix) == 2 and "a" in matrix and "z" not in matrix
        assert matrix.get("a").name == "a"

    def test_unknown_model(self):
        with pytest.raises(UnknownModelError):
            CapabilityMatrix([make_spec("a")]).get("z")

    def test_duplicate_and_empty(self):
        with pytest.raises(CapabilityError):
            CapabilityMatrix([make_spec("a"), make_spec("a")])
        with pytest.raises(CapabilityError):
            CapabilityMatrix([])


@pytest.mark.unit
class TestMatrixLoading:
    def test_from_dict(self):
        matrix = matrix_from_dict({"version": 1, "models": {"a": raw_model(), "b": raw_model(modalities=["text", "image"])}})
        assert matrix.names() == ["a", "b"]
        spec = matrix.get("b")
        assert spec.modalities == frozenset({"text", "image"})
        assert spec.input_per_mtok == 1000 and spec.output_per_mtok == 2000
        assert spec.samples == {"qa": 100}

    def test_date_object_becomes_iso_string(self):
        matrix = matrix_from_dict({"models": {"a": raw_model(evaluated_at=datetime.date(2026, 11, 16))}})
        assert matrix.get("a").evaluated_at == "2026-11-16"

    def test_samples_optional(self):
        body = raw_model()
        del body["samples"]
        assert dict(matrix_from_dict({"models": {"a": body}}).get("a").samples) == {}

    @pytest.mark.parametrize("raw", [
        [],
        {},
        {"models": {}},
        {"models": []},
        {"models": {"a": raw_model()}, "extra": 1},
        {"models": {"a": []}},
        {"models": {"a": {**raw_model(), "mystery": 1}}},
        {"models": {"a": {k: v for k, v in raw_model().items() if k != "scores"}}},
        {"models": {"a": raw_model(price={"input_per_mtok": 1})}},
        {"models": {"a": raw_model(price={"input_per_mtok": 1, "output_per_mtok": 2, "cached": 3})}},
        {"models": {"a": raw_model(price=None)}},
        {"models": {"a": raw_model(modalities="text")}},
        {"models": {"a": raw_model(reasoning_level=9)}},
        {"models": {"a": raw_model(evaluated_at=None)}},
    ])
    def test_bad_format_raises_capability_error(self, raw):
        with pytest.raises(CapabilityError):
            matrix_from_dict(raw)

    def test_error_names_the_model(self):
        with pytest.raises(CapabilityError, match="broken"):
            matrix_from_dict({"models": {"broken": raw_model(max_context=0)}})

    def test_default_file(self):
        matrix = load_matrix()
        assert DEFAULT_CAPABILITIES_PATH.exists()
        assert matrix.names() == ["small-local", "mid-domestic", "strong-default", "code-local"]
        assert [m for m in matrix if "image" in m.modalities] == [matrix.get("strong-default")]
        assert matrix.get("code-local").scores["bsl"] == 0.80
        assert matrix.get("strong-default").personal_data_allowed is False

    def test_load_from_path(self, tmp_path):
        path = tmp_path / "m.yaml"
        path.write_text(
            "models:\n"
            "  a:\n"
            "    scores: {qa: 0.9, writing: 0.9, code: 0.9, bsl: 0.9, logs: 0.9, analysis: 0.9}\n"
            "    languages: {ru: 0.9}\n"
            "    modalities: [text]\n"
            "    json_mode: true\n"
            "    reasoning_level: 1\n"
            "    max_context: 8000\n"
            "    max_output: 1000\n"
            "    personal_data_allowed: false\n"
            "    chars_per_token: 3.0\n"
            "    price: {input_per_mtok: 100, output_per_mtok: 200}\n"
            "    evaluated_at: 2026-11-16\n",
            encoding="utf-8",
        )
        spec = load_matrix(path).get("a")
        assert spec.max_context == 8000 and spec.evaluated_at == "2026-11-16"

    @pytest.mark.parametrize("content", ["", "- a\n- b\n", "just text"])
    def test_load_bad_file(self, tmp_path, content):
        path = tmp_path / "m.yaml"
        path.write_text(content, encoding="utf-8")
        with pytest.raises(CapabilityError):
            load_matrix(path)

    def test_consistent_with_model_registry(self):
        """Общие факты (контекст, ПДн, токенизация, цены) в двух файлах не должны расходиться."""
        from app.routing.registry import load_registry

        try:
            registry = load_registry()
        except Exception:
            pytest.skip("реестр из урока 2.3 ещё не реализован")
        if registry is None:
            pytest.skip("реестр из урока 2.3 ещё не реализован")
        matrix = load_matrix()
        shared = [name for name in matrix.names() if name in registry]
        if not shared:
            pytest.skip("в реестре нет общих моделей")
        for name in shared:
            spec, reg = matrix.get(name), registry.get(name)
            assert spec.max_context == reg.context_window, name
            assert spec.max_output == reg.max_output_tokens, name
            assert spec.personal_data_allowed == reg.personal_data_allowed, name
            assert spec.chars_per_token == reg.chars_per_token, name
            assert spec.input_per_mtok == reg.price.input_per_mtok, name
            assert spec.output_per_mtok == reg.price.output_per_mtok, name


@pytest.mark.unit
class TestRequirements:
    def test_defaults(self):
        r = Requirements(task="qa")
        assert r.language == "ru" and r.modalities == frozenset({"text"}) and r.prefer == "cost"
        assert r.json_output is False and r.reasoning == 0 and r.personal_data is False

    @pytest.mark.parametrize("changes", [
        {"task": "poetry"}, {"language": "de"}, {"input_chars": -1}, {"max_output_tokens": -1},
        {"modalities": frozenset({"text", "audio"})}, {"reasoning": 3}, {"prefer": "speed"},
    ])
    def test_invalid(self, changes):
        values = {"task": "qa", **changes}
        with pytest.raises(ValueError):
            Requirements(**values)


@pytest.mark.unit
class TestViolations:
    def test_clean_request(self):
        assert violations(make_spec(), req()) == []

    def test_image_modality(self):
        assert violations(make_spec(), req(modalities=frozenset({"text", "image"}))) == ["modality:image"]
        spec = make_spec(modalities=frozenset({"text", "image"}))
        assert violations(spec, req(modalities=frozenset({"text", "image"}))) == []

    def test_context(self):
        spec = make_spec(max_context=1000, max_output=200, chars_per_token=2.0)
        assert violations(spec, req(input_chars=1700, max_output_tokens=100)) == ["context"]
        assert violations(spec, req(input_chars=100, max_output_tokens=300)) == ["context"]

    def test_json_mode(self):
        spec = make_spec(json_mode=False)
        assert violations(spec, req(json_output=True)) == ["json_mode"]
        assert violations(spec, req(json_output=False)) == []

    def test_personal_data(self):
        spec = make_spec(personal_data_allowed=False)
        assert violations(spec, req(personal_data=True)) == ["personal_data"]
        assert violations(spec, req(personal_data=False)) == []

    def test_reasoning(self):
        spec = make_spec(reasoning_level=1)
        assert violations(spec, req(reasoning=2)) == ["reasoning"]
        assert violations(spec, req(reasoning=1)) == []

    def test_language_floor_depends_on_task(self):
        spec = make_spec(languages={"ru": 0.70, "en": 0.93})
        assert violations(spec, req("qa", language="ru")) == ["language"]
        assert violations(spec, req("code", language="ru")) == []
        assert violations(spec, req("qa", language="en")) == []

    def test_language_missing_counts_as_zero(self):
        spec = make_spec(languages={"ru": 0.9})
        assert violations(spec, req("qa", language="en")) == ["language"]

    def test_quality_floor(self):
        spec = make_spec(scores={**{t: 0.9 for t in TASKS}, "bsl": 0.52})
        assert violations(spec, req("bsl")) == ["quality"]
        assert violations(spec, req("code")) == []

    def test_order_of_codes(self):
        spec = make_spec(
            modalities=frozenset({"text"}), max_context=1000, max_output=200, json_mode=False,
            personal_data_allowed=False, reasoning_level=0, languages={"ru": 0.5, "en": 0.5},
            scores={t: 0.1 for t in TASKS},
        )
        r = req("qa", input_chars=5000, max_output_tokens=100, modalities=frozenset({"text", "image"}),
                json_output=True, personal_data=True, reasoning=1)
        assert violations(spec, r) == [
            "modality:image", "context", "json_mode", "personal_data", "reasoning", "language", "quality",
        ]


@pytest.mark.unit
class TestFilterAndRank:
    def matrix(self):
        return CapabilityMatrix([
            make_spec("cheap", input_per_mtok=100, output_per_mtok=200, reasoning_level=0),
            make_spec("mid", input_per_mtok=500, output_per_mtok=1000, reasoning_level=1),
            make_spec("strong", input_per_mtok=2000, output_per_mtok=4000, reasoning_level=2,
                      modalities=frozenset({"text", "image"}), personal_data_allowed=False),
        ])

    def test_filter_keeps_matrix_order(self):
        assert [m.name for m in filter_models(self.matrix(), req())] == ["cheap", "mid", "strong"]

    def test_filter_applies_every_constraint(self):
        matrix = self.matrix()
        assert [m.name for m in filter_models(matrix, req(reasoning=1))] == ["mid", "strong"]
        assert [m.name for m in filter_models(matrix, req(personal_data=True))] == ["cheap", "mid"]
        assert [m.name for m in filter_models(matrix, req(modalities=frozenset({"text", "image"})))] == ["strong"]
        assert filter_models(matrix, req(reasoning=2, personal_data=True)) == []

    def test_rank_cost_and_fields(self):
        spec = make_spec("a", scores={**{t: 0.9 for t in TASKS}, "qa": 0.8},
                         chars_per_token=2.0, input_per_mtok=1000, output_per_mtok=2000)
        (ranked,) = rank_models([spec], req("qa", input_chars=2000, max_output_tokens=500))
        assert isinstance(ranked, RankedModel)
        assert ranked.name == "a" and ranked.score == 0.8
        assert ranked.cost_rub == pytest.approx(2.0)          # (1000 * 1000 + 500 * 2000) / 1e6
        assert ranked.cost_per_correct == pytest.approx(2.5)

    def test_rank_uses_each_models_tokenizer(self):
        dense = make_spec("dense", chars_per_token=2.0, input_per_mtok=1000, output_per_mtok=0)
        sparse = make_spec("sparse", chars_per_token=4.0, input_per_mtok=1000, output_per_mtok=0)
        ranked = {r.name: r for r in rank_models([dense, sparse], req(input_chars=4000))}
        assert ranked["dense"].cost_rub == pytest.approx(2.0)
        assert ranked["sparse"].cost_rub == pytest.approx(1.0)

    def test_rank_by_cost_of_correct_answer_not_by_price(self):
        cheap_bad = make_spec("cheap_bad", input_per_mtok=100, output_per_mtok=100,
                              scores={**{t: 0.9 for t in TASKS}, "code": 0.1})
        pricey_good = make_spec("pricey_good", input_per_mtok=300, output_per_mtok=300)
        r = req("code", input_chars=3000, max_output_tokens=100)
        assert [x.name for x in rank_models([cheap_bad, pricey_good], r)] == ["pricey_good", "cheap_bad"]

    def test_rank_prefer_quality(self):
        a = make_spec("a", input_per_mtok=100, output_per_mtok=100, scores={**{t: 0.8 for t in TASKS}})
        b = make_spec("b", input_per_mtok=900, output_per_mtok=900, scores={**{t: 0.95 for t in TASKS}})
        r_cost = req(input_chars=3000, max_output_tokens=100)
        r_quality = req(input_chars=3000, max_output_tokens=100, prefer="quality")
        assert [x.name for x in rank_models([a, b], r_cost)] == ["a", "b"]
        assert [x.name for x in rank_models([a, b], r_quality)] == ["b", "a"]

    def test_rank_ties_by_score_then_name(self):
        a = make_spec("b_name")
        b = make_spec("a_name")
        assert [x.name for x in rank_models([a, b], req(input_chars=300, max_output_tokens=10))] == ["a_name", "b_name"]
        better = make_spec("z", scores={t: 0.95 for t in TASKS}, input_per_mtok=1000 * 0.95, output_per_mtok=2000 * 0.95)
        ranked = rank_models([a, better], req(input_chars=300, max_output_tokens=10))
        assert ranked[0].name == "z"

    def test_zero_score_goes_last(self):
        zero = make_spec("zero", scores={**{t: 0.9 for t in TASKS}, "code": 0.0})
        ok = make_spec("ok", input_per_mtok=5000, output_per_mtok=5000)
        ranked = rank_models([zero, ok], req("code", input_chars=300, max_output_tokens=10))
        assert [x.name for x in ranked] == ["ok", "zero"]
        assert math.isinf(ranked[1].cost_per_correct)

    def test_rank_does_not_filter(self):
        weak = make_spec("weak", scores={t: 0.1 for t in TASKS})
        assert [x.name for x in rank_models([weak], req())] == ["weak"]


@pytest.mark.unit
class TestSelectModel:
    def matrix(self):
        return CapabilityMatrix([
            make_spec("cheap", input_per_mtok=100, output_per_mtok=200, reasoning_level=0),
            make_spec("mid", input_per_mtok=500, output_per_mtok=1000, reasoning_level=1),
            make_spec("strong", input_per_mtok=2000, output_per_mtok=4000, reasoning_level=2,
                      modalities=frozenset({"text", "image"}), personal_data_allowed=False),
        ])

    def test_picks_best_and_gives_fallback(self):
        sel = select_model(self.matrix(), req(input_chars=300, max_output_tokens=100))
        assert isinstance(sel, Selection)
        assert sel.model == "cheap" and sel.fallback == "mid"
        assert [r.name for r in sel.ranked] == ["cheap", "mid", "strong"]
        assert sel.relaxed is False and dict(sel.rejected) == {}

    def test_rejected_lists_reasons(self):
        sel = select_model(self.matrix(), req(reasoning=2, personal_data=True))
        assert sel.model is None and sel.ranked == () and sel.fallback is None
        assert dict(sel.rejected) == {
            "cheap": ("reasoning",), "mid": ("reasoning",), "strong": ("personal_data",),
        }

    def test_single_candidate_has_no_fallback(self):
        sel = select_model(self.matrix(), req(modalities=frozenset({"text", "image"})))
        assert sel.model == "strong" and sel.fallback is None

    def test_unavailable_models_are_skipped(self):
        sel = select_model(self.matrix(), req(input_chars=300, max_output_tokens=100), unavailable=["cheap"])
        assert sel.model == "mid"
        assert sel.rejected["cheap"] == ("unavailable",)
        sel = select_model(self.matrix(), req(modalities=frozenset({"text", "image"})), unavailable={"strong"})
        assert sel.model is None

    def test_quality_floor_is_hard_by_default(self):
        matrix = CapabilityMatrix([
            make_spec("a", scores={**{t: 0.9 for t in TASKS}, "bsl": 0.52}),
            make_spec("b", scores={**{t: 0.9 for t in TASKS}, "bsl": 0.35}),
        ])
        assert select_model(matrix, req("bsl")).model is None

    def test_relax_quality_picks_best_of_weak(self):
        matrix = CapabilityMatrix([
            make_spec("a", scores={**{t: 0.9 for t in TASKS}, "bsl": 0.52}, input_per_mtok=5000),
            make_spec("b", scores={**{t: 0.9 for t in TASKS}, "bsl": 0.35}, input_per_mtok=100),
        ])
        sel = select_model(matrix, req("bsl", input_chars=3000, max_output_tokens=100), relax_quality=True)
        assert sel.model == "a" and sel.relaxed is True
        assert sel.rejected["a"] == ("quality",)

    def test_relax_does_not_touch_hard_constraints(self):
        matrix = CapabilityMatrix([
            make_spec("a", scores={**{t: 0.9 for t in TASKS}, "bsl": 0.52}, personal_data_allowed=False),
        ])
        sel = select_model(matrix, req("bsl", personal_data=True), relax_quality=True)
        assert sel.model is None and sel.relaxed is False

    def test_relax_not_used_when_strict_candidates_exist(self):
        matrix = CapabilityMatrix([
            make_spec("weak", scores={**{t: 0.9 for t in TASKS}, "code": 0.5}),
            make_spec("good"),
        ])
        sel = select_model(matrix, req("code"), relax_quality=True)
        assert sel.model == "good" and sel.relaxed is False

    def test_does_not_modify_matrix(self):
        matrix = self.matrix()
        before = matrix.names()
        select_model(matrix, req(), relax_quality=True, unavailable=["cheap"])
        assert matrix.names() == before and len(matrix) == 3


# ---------------------------------------------------------------------------
# Задание 2: требования из запроса, ModelRouter, сопровождение матрицы
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestDetectors:
    @pytest.mark.parametrize("text,expected", [
        ("Привет, как дела?", "ru"),
        ("How do I reset a password?", "en"),
        ("Покажи SELECT * FROM orders WHERE status = 1", "ru"),
        ("SELECT id FROM orders", "en"),
        ("", "ru"),
        ("12345", "ru"),
    ])
    def test_language(self, text, expected):
        assert detect_language(text) == expected

    @pytest.mark.parametrize("text,intent,expected", [
        ("Напиши SQL-запрос: возвраты по магазинам за неделю", None, "code"),
        ("Что делает cron в этом скрипте?", None, "code"),
        ("SELECT * FROM checks", None, "code"),
        ("Разбери traceback из Python", None, "logs"),
        ("Почему в логе обмена с кассой ошибка 504?", None, "logs"),
        ("Напиши процедуру на встроенном языке 1С", None, "bsl"),
        ("&НаКлиенте Процедура Печать() КонецПроцедуры не компилируется", None, "bsl"),
        ("Как оформить возврат товара без чека?", None, "qa"),
        ("Где найти каталог товаров и диалог с поставщиком?", None, "qa"),
        ("Как восстановить логин в кассовом приложении?", None, "qa"),
        ("Перепиши письмо поставщику вежливее", "drafting", "writing"),
        ("Сравни продажи по регионам", "analytics", "analysis"),
        ("Привет", "smalltalk", "qa"),
        ("Напиши скрипт", "drafting", "code"),
    ])
    def test_task(self, text, intent, expected):
        assert detect_task(text, intent) == expected

    def test_task_is_always_known(self):
        for text in ("", "???", "ёёё"):
            assert detect_task(text) in TASKS


@pytest.mark.unit
class TestRequirementsFrom:
    def test_basic_fields(self):
        r = requirements_from(RouteRequest(text="Напиши SQL для возвратов"), request_class="medium", context_chars=500)
        assert r.task == "code" and r.language == "ru"
        assert r.input_chars == len("Напиши SQL для возвратов") + 500
        assert r.max_output_tokens == 220 and r.request_class == "medium" and r.prefer == "cost"
        assert r.modalities == frozenset({"text"}) and r.json_output is False and r.personal_data is False

    @pytest.mark.parametrize("cls,expected", [("simple", 120), ("medium", 220), ("complex", 800), (None, 800), ("weird", 800)])
    def test_output_by_class(self, cls, expected):
        assert requirements_from(RouteRequest(text="x"), request_class=cls).max_output_tokens == expected

    def test_attachment_means_image(self):
        r = requirements_from(RouteRequest(text="Что на фото ценника?", attachments=1), request_class="simple")
        assert r.modalities == frozenset({"text", "image"})

    def test_json_only_for_model_chosen_tool_calls(self):
        text = RouteRequest(text="Сколько тикетов?")
        assert requirements_from(text, request_class="complex", tool="ticket_stats").json_output is True
        assert requirements_from(text, request_class="medium", tool="ticket_stats").json_output is False
        assert requirements_from(text, request_class="complex", tool="knowledge_search").json_output is False
        assert requirements_from(text, request_class="complex", tool="direct_answer").json_output is False
        assert requirements_from(text, request_class="complex").json_output is False

    def test_personal_data_from_flag_or_tool(self):
        text = RouteRequest(text="Мой остаток отпуска", user_id="emp-1")
        assert requirements_from(text, tool="leave_balance").personal_data is True
        assert requirements_from(text, tool="stock_balance").personal_data is False
        assert requirements_from(text, personal_data=True).personal_data is True
        assert requirements_from(text).personal_data is False

    @pytest.mark.parametrize("text,cls,intent,expected", [
        ("Как оформить возврат?", "simple", None, 0),
        ("Как оформить возврат?", "medium", None, 1),
        ("Как оформить возврат?", "complex", None, 2),
        ("Как оформить возврат?", None, None, 2),
        ("Напиши SQL для возвратов", "simple", None, 0),
        ("Напиши SQL для возвратов", "complex", None, 1),
        ("Напиши SQL для возвратов", None, None, 1),
        ("Сравни продажи", "simple", "analytics", 2),
        ("Найди корневую причину по логам трёх систем", "medium", None, 2),
        ("Сопоставь два договора", "simple", None, 2),
    ])
    def test_reasoning(self, text, cls, intent, expected):
        assert requirements_from(RouteRequest(text=text), intent=intent, request_class=cls).reasoning == expected

    def test_negative_context(self):
        with pytest.raises(ValueError):
            requirements_from(RouteRequest(text="x"), context_chars=-1)

    def test_prefer_is_passed(self):
        assert requirements_from(RouteRequest(text="x"), prefer="quality").prefer == "quality"


@pytest.mark.unit
class TestModelRouter:
    """Сценарии «Навигатора» на реальном файле capabilities.yaml."""

    def test_sql_goes_to_code_local_instead_of_strong(self):
        router = router_for(request_class="complex")
        result = router.route(RouteRequest(text="Напиши SQL-запрос: возвраты по магазинам Приволжья за неделю"))
        assert result.model == "code-local"
        assert result.fallback_model == "mid-domestic"
        assert result.request_class == "complex"
        assert result.reason == "class;capability:code:code-local"

    def test_bsl_only_code_local(self):
        result = router_for().route(RouteRequest(text="Напиши процедуру на встроенном языке 1С для отчёта"))
        assert result.model == "code-local" and result.fallback_model is None

    def test_bsl_without_code_local_is_refused_or_relaxed(self):
        matrix = load_matrix()
        no_code = CapabilityMatrix([m for m in matrix if m.name != "code-local"])
        request = RouteRequest(text="Напиши процедуру на встроенном языке 1С для отчёта")
        strict = router_for(matrix=no_code).route(request)
        assert strict.model == NO_MODEL and strict.fallback_model is None
        assert strict.reason == "class;capability:none:quality,reasoning"
        relaxed = router_for(matrix=no_code, relax_quality=True).route(request)
        assert relaxed.model == "strong-default"
        assert relaxed.reason == "class;capability:bsl:strong-default:relaxed"

    def test_deep_reasoning_stays_on_strong(self):
        result = router_for().route(RouteRequest(text="Найди корневую причину сбоя по логам трёх систем"))
        assert result.model == "strong-default"

    def test_simple_question_goes_to_small(self):
        result = router_for(request_class="simple").route(RouteRequest(text="Как оформить возврат товара без чека?"))
        assert result.model == "small-local" and result.fallback_model == "mid-domestic"

    def test_medium_question_goes_to_mid(self):
        result = router_for(request_class="medium").route(RouteRequest(text="Как оформить возврат товара без чека?"))
        assert result.model == "mid-domestic" and result.fallback_model == "strong-default"

    def test_price_tag_photo_goes_to_strong_without_fallback(self):
        result = router_for(request_class="simple").route(RouteRequest(text="Что написано на ценнике?", attachments=1))
        assert result.model == "strong-default" and result.fallback_model is None

    def test_photo_with_personal_data_has_no_model(self):
        base = FixedRouter(decision(request_class="simple", reason="personal_data:phone"))
        result = ModelRouter(base).route(RouteRequest(text="Что на фото?", attachments=1))
        assert result.model == NO_MODEL
        assert result.reason == "personal_data:phone;capability:none:language,modality:image,personal_data,quality"

    def test_personal_tool_never_reaches_strong(self):
        router = router_for(request_class="simple", tool="leave_balance")
        result = router.route(RouteRequest(text="Какой у меня остаток отпуска?", user_id="emp-1"))
        assert result.model in ("small-local", "mid-domestic")
        assert result.tool == "leave_balance"

    def test_unavailable_model_is_replaced_by_next(self):
        router = router_for(request_class="complex", unavailable=lambda: ["code-local"])
        result = router.route(RouteRequest(text="Напиши SQL-запрос: возвраты по магазинам Приволжья за неделю"))
        assert result.model == "mid-domestic"

    def test_personal_data_detector_failure_fails_closed(self):
        def broken(text):
            raise RuntimeError("detector is down")

        router = router_for(request_class="complex", personal_data_of=broken)
        result = router.route(RouteRequest(text="Проанализируй риски по этому договору поставки"))
        assert result.model == NO_MODEL

    def test_personal_data_detector_true(self):
        router = router_for(request_class="medium", personal_data_of=lambda text: True)
        result = router.route(RouteRequest(text="Как оформить возврат товара без чека?"))
        assert result.model == "mid-domestic"

    def test_intent_failure_is_not_fatal(self):
        def broken(text):
            raise RuntimeError("classifier is down")

        router = router_for(request_class="simple", intent_of=broken)
        assert router.route(RouteRequest(text="Привет")).model == "small-local"

    def test_intent_selects_task(self):
        router = router_for(request_class="simple", intent_of=lambda text: "drafting")
        result = router.route(RouteRequest(text="Перепиши письмо поставщику вежливее"))
        assert result.reason.endswith("capability:writing:small-local")

    def test_empty_base_reason_has_no_leading_semicolon(self):
        result = router_for(reason="").route(RouteRequest(text="Напиши SQL для возвратов"))
        assert result.reason == "capability:code:code-local"

    def test_route_with_selection_returns_details(self):
        router = router_for()
        result, sel, requirements = router.route_with_selection(RouteRequest(text="Напиши SQL для возвратов"))
        assert result.model == sel.model == "code-local"
        assert requirements.task == "code" and requirements.reasoning == 1

    def test_base_errors_are_not_swallowed(self):
        class Broken(Router):
            def route(self, request):
                raise RuntimeError("base failed")

        with pytest.raises(RuntimeError):
            ModelRouter(Broken()).route(RouteRequest(text="x"))

    def test_invalid_prefer(self):
        with pytest.raises(ValueError):
            router_for(prefer="speed")

    def test_default_model_attribute(self):
        assert router_for().default_model == "strong-default"

    def test_request_is_not_modified(self):
        request = RouteRequest(text="Напиши SQL", attachments=0, user_id="emp-1")
        router_for().route(request)
        assert request == RouteRequest(text="Напиши SQL", attachments=0, user_id="emp-1")


@pytest.mark.unit
class TestMaintenance:
    def test_stale_models(self):
        matrix = CapabilityMatrix([
            make_spec("old", evaluated_at="2026-06-01"),
            make_spec("edge", evaluated_at="2026-08-22"),
            make_spec("fresh", evaluated_at="2026-11-16"),
        ])
        assert stale_models(matrix, "2026-11-20") == ["old"]
        assert stale_models(matrix, datetime.date(2026, 11, 20), max_age_days=60) == ["old", "edge"]
        assert stale_models(matrix, "2026-11-20", max_age_days=0) == ["old", "edge", "fresh"]
        with pytest.raises(ValueError):
            stale_models(matrix, "2026-11-20", max_age_days=-1)

    def test_stale_is_strictly_older(self):
        matrix = CapabilityMatrix([make_spec("m", evaluated_at="2026-08-22")])
        assert stale_models(matrix, "2026-11-20") == []      # ровно 90 дней
        assert stale_models(matrix, "2026-11-21") == ["m"]

    def test_default_matrix_is_fresh_in_november(self):
        assert stale_models(load_matrix(), "2026-11-20") == []
        assert stale_models(load_matrix(), "2027-03-01") == load_matrix().names()

    def test_low_confidence(self):
        matrix = CapabilityMatrix([
            make_spec("ok"),
            make_spec("thin", samples={"qa": 100, "code": 20, "bsl": 49, "logs": 50}),
        ])
        assert low_confidence(matrix) == {"thin": ("writing", "code", "bsl", "analysis")}
        assert low_confidence(matrix, min_samples=0) == {}

    def test_low_confidence_on_default_matrix(self):
        weak = low_confidence(load_matrix())
        assert weak == {"code-local": ("qa", "writing", "analysis")}
        assert "small-local" not in weak

    def test_route_change_share(self):
        after = load_matrix()
        before = CapabilityMatrix([m for m in after if m.name != "code-local"])
        sql = requirements_from(RouteRequest(text="Напиши SQL для возвратов"), request_class="complex")
        bsl = requirements_from(RouteRequest(text="Процедура на встроенном языке 1С"), request_class="complex")
        log = requirements_from(RouteRequest(text="Разбери лог обмена с кассой"), request_class="complex")
        deep = requirements_from(RouteRequest(text="Найди корневую причину по логам трёх систем"), request_class="complex")
        simple = requirements_from(RouteRequest(text="Как оформить возврат?"), request_class="simple")
        sample = [sql, sql, sql, bsl, log, deep, simple, simple, simple, simple]
        assert route_change_share(sample, before, after) == pytest.approx(0.5)
        assert route_change_share(sample, after, after) == 0.0
        assert route_change_share([], before, after) == 0.0

    def test_none_counts_as_a_model(self):
        after = load_matrix()
        before = CapabilityMatrix([m for m in after if m.name != "code-local"])
        bsl = requirements_from(RouteRequest(text="Процедура на встроенном языке 1С"), request_class="complex")
        assert route_change_share([bsl], before, after) == 1.0
        assert route_change_share([bsl], before, before) == 0.0


@pytest.mark.integration
class TestCapabilitiesIntegration:
    """Нужны обученный классификатор из урока 3.3 и модель эмбеддингов. Запускать вручную."""

    def test_full_chain_with_classifier(self):
        pytest.skip("Требуется обученный ClassifierRouter и модель эмбеддингов: запустите вручную")
