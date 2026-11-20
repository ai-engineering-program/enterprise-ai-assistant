from types import SimpleNamespace

import pytest

from app.routing.cost import UnknownModelError
from app.routing.router import RouteDecision, RouteRequest, Router
from app.routing.rules import (
    DEFAULT_HEAVY_KEYWORDS,
    DEFAULT_MAX_SIMPLE_CHARS,
    RuleBasedRouter,
    RulesConfig,
    find_heavy_keyword,
    find_personal_data,
    prepare_text,
)

CHEAP = "small-local"
STRONG = "strong-default"


class FakeRegistry:
    """Минимальная замена ModelRegistry: тесты не зависят от задания урока 2.3."""

    def __init__(self, specs):
        self._specs = specs

    def get(self, name):
        try:
            return self._specs[name]
        except KeyError:
            raise UnknownModelError(name) from None


def make_registry(cheap_allows_pd=True):
    return FakeRegistry(
        {
            "small-local": SimpleNamespace(name="small-local", personal_data_allowed=cheap_allows_pd),
            "mid-domestic": SimpleNamespace(name="mid-domestic", personal_data_allowed=True),
            "strong-default": SimpleNamespace(name="strong-default", personal_data_allowed=False),
        }
    )


@pytest.fixture
def router():
    return RuleBasedRouter(make_registry())


def route(router, text, **kwargs):
    return router.route(RouteRequest(text=text, **kwargs))


@pytest.mark.unit
class TestPrepareText:
    def test_lowercase_yo_and_spaces(self):
        assert prepare_text("  Всё   ХОРОШО \n") == "все хорошо"

    def test_latin_lookalikes_inside_cyrillic_word(self):
        # в слове «Проaнaлизируй» буквы «a» латинские
        assert prepare_text("Проaнaлизируй дoговор") == "проанализируй договор"

    def test_pure_latin_word_is_untouched(self):
        assert prepare_text("proanaliziruy") == "proanaliziruy"

    def test_digits_and_punctuation_are_untouched(self):
        assert prepare_text("ИТ-30284, №2418") == "ит-30284, №2418"

    def test_empty(self):
        assert prepare_text("   ") == ""


@pytest.mark.unit
class TestFindPersonalData:
    @pytest.mark.parametrize(
        "text, kinds",
        [
            ("Проверь контрагента ИНН 7701234567", ["inn"]),
            ("ИНН: 770123456789", ["inn"]),
            ("inn 7701234567", ["inn"]),
            ("СНИЛС 123-456-789 01", ["snils"]),
            ("мой снилс 12345678901", ["snils"]),
            ("паспорт 4510 123456", ["passport"]),
            ("Паспорт: 45 10 123456", ["passport"]),
            ("серия и номер 4510 123456", ["passport"]),
            ("позвони на +7 (912) 345-67-89", ["phone"]),
            ("мой номер 8 912 345 67 89", ["phone"]),
            ("89123456789", ["phone"]),
        ],
    )
    def test_detects_each_kind(self, text, kinds):
        assert find_personal_data(text) == kinds

    def test_kinds_come_in_fixed_order_without_repeats(self):
        text = "тел. +7 912 345-67-89, паспорт 4510 123456, ИНН 7701234567, ещё раз 8 912 345 67 89"
        assert find_personal_data(text) == ["inn", "passport", "phone"]

    @pytest.mark.parametrize(
        "text",
        [
            "Телефон службы поддержки",
            "Где график работы магазина №2418?",
            "Какой статус заявки ИТ-30284?",
            "Рассчитай доплату за ночные часы: 43 часов при ставке 216 ₽/ч",
            "Сколько отпускных мне положено за 10 дней при окладе 93000 ₽?",
            "Как заказать справку 2-НДФЛ?",
            "ИНН нужен для договора",
            "Какой ИНН у ООО «Заречье-Агро»?",
        ],
    )
    def test_ordinary_requests_are_not_personal_data(self, text):
        assert find_personal_data(text) == []

    def test_latin_lookalike_in_marker(self):
        # «ИНН» набрано с латинской H
        assert find_personal_data("ИНH 7701234567") == ["inn"]


@pytest.mark.unit
class TestFindHeavyKeyword:
    def test_stem_matches_forms(self):
        assert find_heavy_keyword("Проанализируй договор", DEFAULT_HEAVY_KEYWORDS) == "анализ"
        assert find_heavy_keyword("нужен анализ рисков", DEFAULT_HEAVY_KEYWORDS) == "анализ"

    def test_homoglyph_and_translit(self):
        assert find_heavy_keyword("Проaнализируй", DEFAULT_HEAVY_KEYWORDS) == "анализ"
        assert find_heavy_keyword("proanaliziruy dogovor 8207", DEFAULT_HEAVY_KEYWORDS) == "analiz"

    def test_first_in_keyword_order_wins(self):
        assert find_heavy_keyword("Сравни риски", ("риск", "сравн")) == "риск"
        assert find_heavy_keyword("Сравни риски", ("сравн", "риск")) == "сравн"

    def test_none_when_absent(self):
        assert find_heavy_keyword("Где график работы?", DEFAULT_HEAVY_KEYWORDS) is None

    def test_case_and_yo(self):
        assert find_heavy_keyword("ОБОСНУЙ", DEFAULT_HEAVY_KEYWORDS) == "обоснуй"
        assert find_heavy_keyword("ёж", ("еж",)) == "еж"

    def test_custom_keywords(self):
        assert find_heavy_keyword("подготовь отчёт", ("подготов",)) == "подготов"


@pytest.mark.unit
class TestRulesConfig:
    def test_defaults(self):
        config = RulesConfig()
        assert config.cheap_model == CHEAP
        assert config.strong_model == STRONG
        assert config.max_simple_chars == DEFAULT_MAX_SIMPLE_CHARS == 55

    def test_non_positive_threshold_rejected(self):
        with pytest.raises(ValueError):
            RulesConfig(max_simple_chars=0)

    def test_same_model_rejected(self):
        with pytest.raises(ValueError):
            RulesConfig(cheap_model=CHEAP, strong_model=CHEAP)


@pytest.mark.unit
class TestRuleBasedRouterSetup:
    def test_is_a_router(self, router):
        assert isinstance(router, Router)

    def test_unknown_model_fails_at_startup(self):
        with pytest.raises(UnknownModelError):
            RuleBasedRouter(make_registry(), RulesConfig(cheap_model="tiny-unknown"))
        with pytest.raises(UnknownModelError):
            RuleBasedRouter(make_registry(), RulesConfig(strong_model="giant-unknown"))

    def test_cheap_model_without_personal_data_is_rejected(self):
        with pytest.raises(ValueError):
            RuleBasedRouter(make_registry(cheap_allows_pd=False))

    def test_old_request_constructor_still_works(self):
        request = RouteRequest(text="x", request_id="r1", department="hr")
        assert request.attachments == 0


@pytest.mark.unit
class TestRuleBasedRouterDecisions:
    def test_short_plain_goes_to_cheap(self, router):
        decision = route(router, "Где график работы магазина №2418?", department="store_ops")
        assert isinstance(decision, RouteDecision)
        assert decision.model == CHEAP
        assert decision.request_class == "simple"
        assert decision.fallback_model == STRONG
        assert decision.reason == "short_plain"

    def test_threshold_is_inclusive(self, router):
        assert route(router, "я" * 55).model == CHEAP
        decision = route(router, "я" * 56)
        assert decision.model == STRONG
        assert decision.reason == "long_text"

    def test_length_ignores_extra_whitespace(self, router):
        assert route(router, "  " + "я" * 55 + "   ").model == CHEAP
        assert route(router, "я   " * 14).model == CHEAP  # 14 слов, 27 символов после схлопывания

    def test_custom_threshold(self):
        router = RuleBasedRouter(make_registry(), RulesConfig(max_simple_chars=10))
        assert route(router, "Как дела?").model == CHEAP
        assert route(router, "Как оформить отпуск?").model == STRONG

    def test_keyword_goes_to_strong(self, router):
        decision = route(router, "Проанализируй риски")
        assert decision.model == STRONG
        assert decision.reason == "keyword:анализ"
        assert decision.request_class is None
        assert decision.fallback_model is None

    def test_keyword_with_homoglyph_and_translit(self, router):
        assert route(router, "Проaнализируй").model == STRONG
        assert route(router, "proanaliziruy").model == STRONG

    def test_legal_department_goes_to_strong(self, router):
        decision = route(router, "Привет", department="legal")
        assert decision.model == STRONG
        assert decision.reason == "department:legal"

    def test_other_department_short_goes_to_cheap(self, router):
        assert route(router, "Привет", department="hr").model == CHEAP

    def test_department_rule_can_be_switched_off(self):
        router = RuleBasedRouter(make_registry(), RulesConfig(strong_departments=frozenset()))
        assert route(router, "Привет", department="legal").model == CHEAP

    def test_attachments_go_to_strong(self, router):
        decision = route(router, "Что тут?", attachments=2)
        assert decision.model == STRONG
        assert decision.reason == "attachments:2"
        assert route(router, "Что тут?", attachments=0).model == CHEAP

    def test_personal_data_goes_to_cheap_resident_model(self, router):
        decision = route(router, "Оформи справку, паспорт 4510 123456")
        assert decision.model == CHEAP
        assert decision.reason == "personal_data:passport"
        assert decision.request_class is None
        assert decision.fallback_model is None

    def test_personal_data_reason_lists_kinds(self, router):
        decision = route(router, "ИНН 7701234567, тел. +7 912 345-67-89")
        assert decision.reason == "personal_data:inn,phone"

    def test_personal_data_beats_every_other_rule(self, router):
        text = "Проанализируй договор, ИНН 7701234567. " + "очень длинное описание " * 10
        decision = route(router, text, department="legal", attachments=3)
        assert decision.model == CHEAP
        assert decision.reason.startswith("personal_data")

    def test_strong_model_never_gets_personal_data(self, router):
        registry = make_registry()
        samples = [
            "ИНН 7701234567",
            "Сопоставь условия поставщиков, телефон директора 8 912 345 67 89",
            "СНИЛС 123-456-789 01 " * 20,
            "паспорт 4510 123456",
        ]
        for text in samples:
            for department in ("legal", "hr", ""):
                decision = route(router, text, department=department, attachments=1)
                assert registry.get(decision.model).personal_data_allowed, text

    def test_other_pair_from_registry(self):
        router = RuleBasedRouter(
            make_registry(), RulesConfig(cheap_model="mid-domestic", strong_model="strong-default")
        )
        assert route(router, "Привет").model == "mid-domestic"
        assert route(router, "Сравни условия акции").model == STRONG

    def test_deterministic_and_pure(self, router):
        request = RouteRequest(text="Проанализируй договор", department="legal", attachments=1)
        assert router.route(request) == router.route(request)
        assert request.text == "Проанализируй договор"


@pytest.mark.unit
class TestKnownLimits:
    """Пределы подхода: тесты фиксируют ошибки, которые правилами не исправить (см. урок 3.3)."""

    @pytest.mark.parametrize(
        "text",
        [
            "Стоит ли продлевать аренду в Тюмени?",
            "Почему упали продажи молока в ЦФО?",
            "Можно ли расторгнуть допсоглашение №12?",
        ],
    )
    def test_short_complex_question_goes_cheap(self, router, text):
        assert route(router, text, department="category_mgmt").model == CHEAP

    @pytest.mark.parametrize(
        "text",
        [
            "Подскажите, пожалуйста, как мне оформить отпуск, если я ещё не отработал шесть месяцев",
            "Куда сдавать анализы для медицинской книжки?",
        ],
    )
    def test_long_or_keyword_simple_question_goes_strong(self, router, text):
        assert route(router, text, department="hr").model == STRONG


@pytest.mark.unit
class TestWithRealRegistry:
    def test_router_accepts_registry_from_lesson_2_3(self):
        from app.routing.registry import load_registry

        try:
            registry = load_registry()
        except Exception:
            registry = None
        if registry is None or "small-local" not in registry:
            pytest.skip("Реестр из урока 2.3 ещё не реализован")
        router = RuleBasedRouter(registry)
        assert route(router, "Привет").model == CHEAP
        assert route(router, "Проанализируй договор").model == STRONG


@pytest.mark.integration
class TestRulesIntegration:
    def test_shadow_comparison_on_real_models(self):
        pytest.skip("Требуются ключи провайдеров и доступ к моделям — запускается вручную (урок 3.2)")
