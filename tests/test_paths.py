import pytest

from app.routing.paths import (
    ASYNC_PATH,
    FAST_PATH,
    PATH_CONFIGS,
    SLOW_PATH,
    STAGE_SECONDS,
    TEMPLATES,
    PathDecision,
    PipelineConfig,
    find_long_task_marker,
    find_retrieval_marker,
    match_template,
    normalize_text,
    select_path,
)
from app.routing.router import RouteDecision, RouteRequest


def decide(text, cls="simple", model="small-local", **request_kwargs):
    request = RouteRequest(text=text, **request_kwargs)
    return select_path(request, RouteDecision(model=model, request_class=cls))


def make_config(**changes):
    values = dict(
        model="small-local", retrieval=False, top_k=0, tools=False, history_pairs=1,
        validation="light", max_output_tokens=150, deadline_s=2.0, stream=False,
    )
    values.update(changes)
    return PipelineConfig(**values)


@pytest.mark.unit
class TestNormalizeAndTemplatesUnit:
    def test_normalize_text(self):
        assert normalize_text("  Спасибо!!  ") == "спасибо"
        assert normalize_text("Ёлка, ЕЩЁ  раз...") == "елка еще раз"
        assert normalize_text("Спасибо, а как оформить отпуск?") == "спасибо а как оформить отпуск"

    def test_chitchat_matches_template(self):
        assert match_template("Спасибо!") == TEMPLATES["спасибо"]
        assert match_template("  ДОБРЫЙ   день. ") == TEMPLATES["добрый день"]
        assert match_template("Понял") == TEMPLATES["понял"]

    def test_question_with_thanks_is_not_template(self):
        assert match_template("Спасибо, а как оформить отпуск?") is None
        assert match_template("спасибо за приказ №15, а где он лежит") is None

    def test_empty_text_is_not_template(self):
        assert match_template("") is None
        assert match_template("   ") is None


@pytest.mark.unit
class TestMarkersUnit:
    def test_retrieval_marker_found_by_stem(self):
        assert find_retrieval_marker("Где лежит регламент закрытия смены?") == "регламент"
        assert find_retrieval_marker("Сколько дней отпуска положено?") == "сколько дн"

    def test_personal_markers_need_word_boundaries(self):
        assert find_retrieval_marker("Какой мой остаток отпуска") == " мой "
        assert find_retrieval_marker("Мой остаток отпуска") == " мой "
        # «мойка» не должна срабатывать как «мой»
        assert find_retrieval_marker("Где мойка для тележек") is None

    def test_first_marker_in_tuple_order(self):
        assert find_retrieval_marker("Договор и приказ") == "приказ"

    def test_plain_small_talk_has_no_marker(self):
        assert find_retrieval_marker("Как тебя зовут?") is None

    def test_long_task_marker(self):
        assert find_long_task_marker("Сравни три версии договора") == "сравни"
        assert find_long_task_marker("Подготовь отчёт по магазинам") == "подготовь отчет"
        assert find_long_task_marker("Где касса?") is None


@pytest.mark.unit
class TestPipelineConfigUnit:
    def test_valid_config(self):
        assert make_config().validation == "light"

    def test_unknown_validation_rejected(self):
        with pytest.raises(ValueError):
            make_config(validation="strict")

    def test_retrieval_and_top_k_must_agree(self):
        with pytest.raises(ValueError):
            make_config(retrieval=False, top_k=3)
        with pytest.raises(ValueError):
            make_config(retrieval=True, top_k=0)

    def test_non_positive_limits_rejected(self):
        with pytest.raises(ValueError):
            make_config(max_output_tokens=0)
        with pytest.raises(ValueError):
            make_config(deadline_s=0)

    def test_none_deadline_is_allowed(self):
        assert make_config(deadline_s=None).deadline_s is None

    def test_stages_of_default_paths(self):
        assert PATH_CONFIGS[FAST_PATH].stages() == ("router", "validate_light")
        assert PATH_CONFIGS[SLOW_PATH].stages() == (
            "router", "embed", "search", "rerank", "assemble", "validate_full",
        )

    def test_no_validation_has_no_stage(self):
        assert make_config(validation="none").stages() == ("router",)

    def test_overhead_seconds_matches_lesson_numbers(self):
        assert PATH_CONFIGS[FAST_PATH].overhead_seconds() == pytest.approx(0.05)
        assert PATH_CONFIGS[SLOW_PATH].overhead_seconds() == pytest.approx(1.24)
        assert PATH_CONFIGS[SLOW_PATH].overhead_seconds() == pytest.approx(
            sum(STAGE_SECONDS[s] for s in PATH_CONFIGS[SLOW_PATH].stages())
        )


@pytest.mark.unit
class TestSelectPathUnit:
    def test_thanks_goes_to_template(self):
        result = decide("Спасибо!")
        assert isinstance(result, PathDecision)
        assert result.path == FAST_PATH
        assert result.template == TEMPLATES["спасибо"]
        assert result.reason == "template"
        assert result.config.model is None

    def test_simple_question_without_markers_goes_fast(self):
        result = decide("Как тебя зовут?")
        assert result.path == FAST_PATH
        assert result.template is None
        assert result.reason == "fast_simple"
        assert result.config.model == "small-local"
        assert result.config.retrieval is False

    def test_simple_question_needing_documents_goes_slow_on_small_model(self):
        result = decide("Где лежит регламент закрытия смены?")
        assert result.path == SLOW_PATH
        assert result.reason == "needs_retrieval:регламент"
        assert result.config.retrieval is True
        assert result.config.model == "small-local"   # медленный путь не значит «сильная модель»

    def test_personal_question_goes_slow(self):
        result = decide("Какой у меня остаток отпуска?")
        assert result.path == SLOW_PATH
        assert result.reason.startswith("needs_retrieval:")

    def test_unknown_class_goes_slow(self):
        result = decide("Спасибо!", cls=None, model="strong-default")
        assert result.path == SLOW_PATH
        assert result.reason == "unknown_class"
        assert result.template is None

    def test_medium_goes_slow_with_router_model(self):
        result = decide("Как оформить командировку в Казань?", cls="medium", model="mid-domestic")
        assert result.path == SLOW_PATH
        assert result.reason == "standard"
        assert result.config.model == "mid-domestic"

    def test_complex_without_long_task_goes_slow(self):
        result = decide("Оцени риски по условиям поставки", cls="complex", model="strong-default")
        assert result.path == SLOW_PATH
        assert result.reason == "standard"
        assert result.config.model == "strong-default"

    def test_compare_contracts_goes_async(self):
        result = decide("Сравни три версии договора", cls="complex", model="strong-default")
        assert result.path == ASYNC_PATH
        assert result.reason == "long_task:сравни"
        assert result.config.deadline_s is None
        assert result.config.model == "strong-default"

    def test_complex_with_many_attachments_goes_async(self):
        result = decide("Что изменилось?", cls="complex", model="strong-default", attachments=3)
        assert result.path == ASYNC_PATH
        assert result.reason == "long_task:attachments=3"

    def test_medium_with_marker_is_not_async(self):
        result = decide("Сравни два тарифа", cls="medium", model="mid-domestic")
        assert result.path == SLOW_PATH

    def test_attachments_block_fast_path(self):
        result = decide("Что тут написано?", attachments=1)
        assert result.path == SLOW_PATH
        assert result.reason == "attachments:1"

    def test_attachments_block_template(self):
        result = decide("Спасибо!", attachments=1)
        assert result.path == SLOW_PATH

    def test_legal_department_goes_slow(self):
        result = decide("Как тебя зовут?", department="legal")
        assert result.path == SLOW_PATH
        assert result.reason == "department:legal"

    def test_thanks_from_legal_still_template(self):
        assert decide("Спасибо!", department="legal").path == FAST_PATH

    def test_router_error_decision_goes_slow(self):
        request = RouteRequest(text="Спасибо!")
        decision = RouteDecision(model="strong-default", reason="router_error")
        assert select_path(request, decision).path == SLOW_PATH

    def test_inputs_and_shared_configs_are_not_mutated(self):
        before = dict(PATH_CONFIGS)
        request = RouteRequest(text="Где лежит регламент?")
        decision = RouteDecision(model="small-local", request_class="simple")
        select_path(request, decision)
        assert request == RouteRequest(text="Где лежит регламент?")
        assert decision == RouteDecision(model="small-local", request_class="simple")
        assert PATH_CONFIGS == before
        assert PATH_CONFIGS[SLOW_PATH].model == "strong-default"
