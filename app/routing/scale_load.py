from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

from app.routing.cost import CostCalculator
from app.routing.cost_forecast import LADOGA_CLASSES, RequestClass, ScaleScenario


__all__ = [
    "DEFAULT_MODEL",
    "PEAK_HOUR_SHARE",
    "STORM_RETRY_RATE",
    "PEAK_WINDOW_SHARE",
    "RAMP_START",
    "RAMP_END",
    "SCENARIO_TODAY",
    "SCENARIO_Q1",
    "GROWTH_STEPS",
    "CostForecast",
    "single_model",
    "route_classes",
    "quotas_from_registry",
    "peak_concurrency",
    "utilization",
    "retry_rate_under_load",
    "monthly_retry_rate",
    "forecast",
    "find_breakpoint",
    "attribute_growth",
]

DEFAULT_MODEL = "strong-default"
SECONDS_PER_HOUR = 3600
PEAK_HOUR_SHARE = 5_800 / 1_200_000   # доля месячных запросов в самый загруженный час (урок 1.3: 5 800 при 1,2 млн)
STORM_RETRY_RATE = 0.35               # доля запросов с потерянной попыткой в разгар лавины повторов
PEAK_WINDOW_SHARE = 0.30              # доля запросов, приходящихся на «часы пика» (около трёх часов в сутках)
RAMP_START = 1.0                      # загрузка квоты, с которой повторы начинают расти
RAMP_END = 1.5                        # загрузка квоты, при которой лавина достигает полной силы

# Сегодня: 8 000 активных сотрудников, 1,2 млн запросов в месяц (счёт ≈ 3,6 млн ₽ на одной сильной модели).
SCENARIO_TODAY = ScaleScenario(users=8_000)

# Следующий квартал (текст 1 урока): +4 000 сотрудников из новых регионов, длинные диалоги,
# рост поиска, цикл вызовов инструментов у 8% запросов, веерная проверка у 4%.
_DIALOGS_Q1 = {1: 0.65, 2: 0.12, 4: 0.10, 8: 0.08, 12: 0.05}
SCENARIO_Q1 = ScaleScenario(
    users=12_000,
    dialog_lengths=_DIALOGS_Q1,
    rag_factor=1.5,
    tool_loop_share=0.08,
    fanout_share=0.04,
)

# Изменения по одному, в порядке из текста урока; передаются в attribute_growth.
GROWTH_STEPS: tuple[tuple[str, dict[str, Any]], ...] = (
    ("пользователи +50%", {"users": 12_000}),
    ("длинные диалоги", {"dialog_lengths": _DIALOGS_Q1}),
    ("рост поиска", {"rag_factor": 1.5}),
    ("цикл вызовов", {"tool_loop_share": 0.08}),
    ("веерная проверка", {"fanout_share": 0.04}),
)


@dataclass(frozen=True)
class CostForecast:
    requests: float          # запросов в месяц
    utilization: float       # загрузка квоты самой нагруженной модели в час пика (1.0 — квота исчерпана)
    retry_rate: float        # среднемесячная доля запросов с потерянной попыткой с учётом лавины
    cost_per_request: float  # ₽ на запрос
    monthly_total: float     # ₽ в месяц


def single_model(
    classes: tuple[RequestClass, ...] = LADOGA_CLASSES,
    model: str = DEFAULT_MODEL,
) -> dict[str, str]:
    # TODO: {имя_класса: model} для всех классов — маршрутизации нет, всё на одной модели
    ...


def route_classes(registry: Any, classes: tuple[RequestClass, ...] = LADOGA_CLASSES) -> dict[str, str]:
    # TODO: для каждого класса взять registry.candidates(min_capability=класс.capability) и выбрать ПЕРВОГО кандидата
    #       (самая слабая достаточная модель — так упорядочивает candidates урок 2.3)
    # TODO: нет ни одного кандидата -> ValueError с именем класса
    ...


def quotas_from_registry(registry: Any) -> dict[str, int]:
    # TODO: {имя_модели: max_concurrent} по всем моделям реестра (реестр умеет итерироваться по ModelSpec)
    ...


def peak_concurrency(
    scenario: ScaleScenario,
    class_models: Mapping[str, str],
    classes: tuple[RequestClass, ...] = LADOGA_CLASSES,
    peak_hour_share: float = PEAK_HOUR_SHARE,
) -> dict[str, float]:
    # TODO: запросов в секунду в час пика: rps = requests_per_month * peak_hour_share / SECONDS_PER_HOUR
    # TODO: множитель нагрузки на слоты: f = (1 + tool_loop_share * (tool_loop_calls - 1))
    #                                      * (1 + fanout_share * (fanout_copies - 1))
    #       (каждое обращение цикла и каждая копия веерного запроса занимают слот)
    # TODO: занятых слотов у модели = сумма по её классам: rps * share * hold_seconds * f (закон Литтла, урок 1.3)
    # TODO: вернуть {модель: слотов}; в словаре только модели, у которых есть классы
    ...


def utilization(peak: Mapping[str, float], quotas: Mapping[str, int]) -> float:
    # TODO: максимум по моделям слотов / квота; пустой peak -> 0.0
    # TODO: у модели нет квоты в quotas -> UnknownModelError(модель) (из app.routing.cost)
    ...


def retry_rate_under_load(
    utilization_: float,
    base_rate: float,
    storm_rate: float,
    ramp_start: float = RAMP_START,
    ramp_end: float = RAMP_END,
) -> float:
    # TODO: загрузка <= ramp_start -> base_rate; >= ramp_end -> storm_rate;
    #       между ними — линейный рост от base_rate до storm_rate
    # TODO: ramp_end <= ramp_start или storm_rate < base_rate -> ValueError
    ...


def monthly_retry_rate(
    utilization_: float,
    base_rate: float,
    storm_rate: float,
    peak_window_share: float = PEAK_WINDOW_SHARE,
    ramp_start: float = RAMP_START,
    ramp_end: float = RAMP_END,
) -> float:
    # TODO: вне часов пика повторы обычные, в часы пика — по retry_rate_under_load:
    #       (1 - peak_window_share) * base_rate + peak_window_share * retry_rate_under_load(...)
    # TODO: peak_window_share вне [0, 1] -> ValueError
    ...


def forecast(
    calculator: CostCalculator,
    scenario: ScaleScenario,
    class_models: Mapping[str, str],
    quotas: Mapping[str, int],
    *,
    classes: tuple[RequestClass, ...] = LADOGA_CLASSES,
    storm_rate: float = STORM_RETRY_RATE,
    peak_window_share: float = PEAK_WINDOW_SHARE,
) -> CostForecast:
    # TODO: u = utilization(peak_concurrency(...), quotas)
    # TODO: итоговая доля повторов = monthly_retry_rate(u, scenario.retry_rate, storm_rate, peak_window_share)
    # TODO: пересчитать сценарий с этой долей (dataclasses.replace(scenario, retry_rate=...)) —
    #       исходный сценарий НЕ менять — и взять cost_per_request из app.routing.cost_forecast
    # TODO: вернуть CostForecast(requests, u, итоговая доля повторов, стоимость запроса, месячный счёт)
    ...


def find_breakpoint(
    f: Callable[[int], float],
    target: float,
    lo: int,
    hi: int,
) -> int | None:
    # TODO: наименьшее целое x из [lo, hi], для которого f(x) >= target; f не убывает (бинарный поиск)
    # TODO: f(lo) >= target -> lo; f(hi) < target -> None; lo > hi -> ValueError
    # TODO: f вызывать не более ~log2(hi - lo) + 2 раз (расчёт месяца — не бесплатный)
    ...


def attribute_growth(
    calculator: CostCalculator,
    base: ScaleScenario,
    steps: Sequence[tuple[str, Mapping[str, Any]]],
    class_models: Mapping[str, str],
    quotas: Mapping[str, int],
    **forecast_kwargs: Any,
) -> list[tuple[str, float]]:
    # TODO: первая строка — ("Сегодня", месячный счёт base по forecast(...))
    # TODO: затем по шагам НАКОПИТЕЛЬНО: сценарий = dataclasses.replace(предыдущий, **изменения шага);
    #       строка — (подпись шага, месячный счёт нового сценария)
    # TODO: forecast_kwargs передавать в forecast (storm_rate и т. д.); base не менять
    ...
