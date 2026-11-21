from __future__ import annotations

import contextvars
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Collection, Iterable, Mapping, Sequence

from app.routing.budget import BLOCKED_MODEL, BudgetLedger, BudgetRouter, DowngradePolicy
from app.routing.capabilities import NO_MODEL, CapabilityMatrix, ModelRouter, requirements_from
from app.routing.cascade import CascadeLevel, CascadeRouter, CascadeStats
from app.routing.cascade_guard import FallbackCapacity, RouteBreaker, call_with_cascade_guard, make_capacities
from app.routing.control_plane import DynamicRouter
from app.routing.experiments import CanaryRouter, Experiment
from app.routing.fallback import FallbackBook, exhausted_action, make_admit
from app.routing.modes import ACTION_QUEUE, ACTION_REFUSE, Mode, apply_mode
from app.routing.objectives import (
    RELAXABLE,
    ModelProfile,
    PolicyBook,
    PolicyRouter,
    RequestNeeds,
    make_tier_of,
    needs_from_requirements,
)
from app.routing.paths import select_path
from app.routing.retry import RetryBudget, RetryingCaller, RetryStats, make_budgets
from app.routing.router import SAFE_MODEL, RouteDecision, RouteRequest, Router, route_safely
from app.routing.tools import ToolRegistry, ToolRouter


__all__ = [
    "STATUS_OK",
    "STATUS_TEMPLATE",
    "STATUS_QUEUED",
    "STATUS_REFUSED",
    "RoutingConfig",
    "PipelineStack",
    "RuntimeState",
    "ServeResult",
    "make_needs_of",
    "BudgetGuardRouter",
    "build_stack",
    "build_pipeline",
    "make_runtime",
    "serve",
]

logger = logging.getLogger(__name__)

STATUS_OK = "ok"                # ответ дала модель (основная или запасная)
STATUS_TEMPLATE = "template"    # готовый ответ без вызова модели (путь fast, урок 4.1)
STATUS_QUEUED = "queued"        # запрос принят, ответ придёт уведомлением (урок 6.3)
STATUS_REFUSED = "refused"      # честный отказ: модели нет, бюджет исчерпан, цепочка исчерпана


@dataclass
class RoutingConfig:
    """Всё, что нужно для сборки слоя маршрутизации. Тяжёлые части (модели, сеть) передаёт вызывающий код,
    поэтому в тестах их заменяют заглушками."""

    levels: Sequence[CascadeLevel]                              # уровни каскада: правила, классификатор, LLM (урок 5.3)
    intent_of: Callable[[str], str | None]                      # намерение запроса (урок 3.3)
    personal_data_of: Callable[[str], bool]                     # детектор ПДн (урок 3.1)
    matrix: CapabilityMatrix                                    # матрица возможностей (урок 5.2)
    book: PolicyBook                                            # политики уровней обслуживания (урок 5.4)
    profiles: Mapping[str, Mapping[str, ModelProfile]]          # профили моделей (урок 5.4)
    fallbacks: FallbackBook                                     # цепочки запасных моделей (урок 6.1)
    experiments: Sequence[Experiment] = ()                      # эксперименты (урок 7.2)
    user_tiers: Mapping[str, str] = field(default_factory=dict) # сотрудник -> уровень (например, руководство)
    tools: ToolRegistry | None = None                           # None -> реестр по умолчанию (урок 5.1)
    ledger: BudgetLedger | None = None                          # None -> слой бюджета не подключается (урок 3.4)
    downgrade: DowngradePolicy | None = None
    dynamic: DynamicRouter | None = None                        # None -> без динамики (урок 7.3)
    unavailable: Callable[[], Iterable[str]] | None = None      # модели, которые сейчас недоступны
    default_model: str = "strong-default"                       # когда ни один уровень каскада не решил
    cascade_stats: CascadeStats | None = None


@dataclass
class PipelineStack:
    """Собранные слои. Наружу нужен router, остальное — для замен модели, метрик и тестов."""

    router: Router
    cascade: CascadeRouter
    policy: PolicyRouter
    tier_of: Callable[[RouteRequest], str]
    canary: CanaryRouter | None = None
    budget: Router | None = None


@dataclass
class RuntimeState:
    """Живое состояние вызова моделей: бюджеты повторов, ёмкость, предохранители. Один набор на процесс."""

    budgets: Mapping[str, RetryBudget]
    capacities: Mapping[str, FallbackCapacity]
    breakers: Mapping[str, RouteBreaker]
    retry_stats: RetryStats = field(default_factory=RetryStats)

    def open_models(self) -> frozenset[str]:
        # TODO: модели, чей предохранитель сейчас не пропускает трафик (состояние не closed)
        ...


@dataclass(frozen=True)
class ServeResult:
    status: str                       # STATUS_*
    decision: RouteDecision           # итоговое решение маршрутизации (после режима)
    path: str                         # "fast" / "slow" / "async"
    mode: Mode
    model: str | None = None          # кто реально ответил; None, если модель не вызывалась
    text: str | None = None           # ответ модели или шаблон
    notice: str | None = None         # текст пользователю (деградация, очередь)
    reason: str = ""                  # все сегменты причин: слева сбои и повторы, справа решение маршрутизации
    headers: Mapping[str, str] = field(default_factory=dict)   # X-Model, X-Path, X-Mode, X-Request-Class, X-Fallback-From


# ----------------------------------------------------------------------------------------------------------------------
# Задание 1, часть 1: вспомогательные части слоя
# ----------------------------------------------------------------------------------------------------------------------

def make_needs_of(
    intent_of: Callable[[str], str | None],
    personal_data_of: Callable[[str], bool],
) -> Callable[[RouteRequest, RouteDecision], RequestNeeds]:
    # Жёсткие потребности запроса для PolicyRouter: ПДн, изображения, размер. Те же факты, что видит ModelRouter (урок 5.2).
    # TODO: вернуть функцию needs_of(request, decision) -> RequestNeeds:
    #   1. намерение: intent_of(request.text); исключение -> logger.exception(...) и None
    #   2. ПДн: "personal_data" в decision.reason ИЛИ personal_data_of(request.text) вернула True;
    #      personal_data_of бросила исключение -> logger.exception(...) и считать, что ПДн ЕСТЬ (как в уроке 5.2)
    #   3. req = requirements_from(request, intent=..., tool=decision.tool, request_class=decision.request_class,
    #      personal_data=...) из app.routing.capabilities, затем needs_from_requirements(req) из app.routing.objectives
    # Функция не обращается к сети и не меняет request и decision.
    ...


class BudgetGuardRouter(Router):
    """Слой бюджета, который не может обойти жёсткие ограничения.

    BudgetRouter (урок 3.4) понижает модель по лестнице, не зная про ПДн, контекст и пороги качества. Здесь его решение
    проходит через PolicyRouter.substitute (урок 5.4) — как любая другая замена модели.
    """

    def __init__(
        self,
        inner: Router,
        ledger: BudgetLedger,
        policy: Any,
        downgrade: DowngradePolicy | None = None,
        *,
        budget_factory: Callable[[Router, BudgetLedger, DowngradePolicy | None], Router] = BudgetRouter,
    ) -> None:
        # policy — любой объект с методом substitute(request, decision, new_model, source) -> RouteDecision.
        # TODO: сохранить policy; запомнить в self._last = contextvars.ContextVar(...) решение inner: обернуть inner
        #       в маленький маршрутизатор, который вызывает inner.route(request), кладёт результат в self._last
        #       и возвращает его; self._budget = budget_factory(эта_обёртка, ledger, downgrade)
        # TODO: self.default_model = getattr(inner, "default_model", "strong-default"); super().__init__ не вызывать
        ...

    def route(self, request: RouteRequest) -> RouteDecision:
        # 1. after = self._budget.route(request); before = решение inner, запомненное при этом вызове
        # 2. модель не менялась (after.model == before.model), или бюджет вернул отказ (model == BLOCKED_MODEL),
        #    или before не запомнено -> вернуть after как есть
        # 3. checked = self.policy.substitute(request, before, after.model, "budget")
        #    замена принята (checked.model == after.model): вернуть after с fallback_model из checked и reason =
        #    after.reason + ";substituted:budget:" + модель
        #    замена отклонена (checked.model == before.model): модель остаётся прежней — вернуть before с
        #    reason = after.reason + ";" + последний сегмент checked.reason (substitution_rejected:budget:<модель>:<коды>)
        #    Расход на дорогой модели лучше нарушения ПДн или порога качества; отказ по бюджету — только BLOCK
        # 4. substitute бросил исключение -> logger.exception(...) и вернуть before (ломаемся в безопасную сторону)
        # 5. request, after и before не изменять (dataclasses.replace)
        ...


# ----------------------------------------------------------------------------------------------------------------------
# Задание 1, часть 2: сборка слоя
# ----------------------------------------------------------------------------------------------------------------------

def build_stack(config: RoutingConfig) -> PipelineStack:
    # Порядок слоёв (каждый оборачивает предыдущий) — урок 7.4, текст 3. Менять порядок нельзя: тесты проверяют сегменты reason.
    #   1. cascade = CascadeRouter(config.levels, default_model=config.default_model, stats=config.cascade_stats)
    #   2. tools   = ToolRouter(cascade, intent_of=config.intent_of, registry=config.tools)       (урок 5.1)
    #   3. models  = ModelRouter(tools, matrix=config.matrix, intent_of=config.intent_of,
    #                            personal_data_of=config.personal_data_of, unavailable=config.unavailable)   (урок 5.2)
    #   4. tier_of = make_tier_of(config.book, config.user_tiers); needs_of = make_needs_of(...)
    #      policy  = PolicyRouter(models, config.book, profiles, tier_of=tier_of, needs_of=needs_of,
    #                             signals_of=..., admissible_of=...)                                   (урок 5.4)
    #      Есть config.dynamic: profiles = dynamic.profiles(), signals_of = dynamic.signals_of,
    #      admissible_of = dynamic.admissible_of, затем dynamic.bind(policy), и следующий слой оборачивает dynamic
    #      (он дописывает cfg:<версия>). Нет dynamic: profiles = config.profiles, следующий слой оборачивает policy  (урок 7.3)
    #   5. canary  = CanaryRouter(следующий_слой, config.experiments, policy, tier_of=tier_of,
    #                             intent_of=config.intent_of)    — только если experiments не пуст     (урок 7.2)
    #   6. budget  = BudgetGuardRouter(слой_выше, config.ledger, policy, config.downgrade)
    #                — только если ledger задан                                                         (уроки 3.4, 5.4)
    #   router = самый внешний слой
    # TODO: ошибки конфигурации (неизвестная модель, пустой каскад) должны падать ЗДЕСЬ, при сборке, а не на запросе
    # TODO: сборка не обращается к сети и не читает файлы: всё передано в config
    ...


def build_pipeline(config: RoutingConfig) -> Router:
    # TODO: самый внешний маршрутизатор из build_stack(config)
    ...


# ----------------------------------------------------------------------------------------------------------------------
# Задание 1, часть 3: вызов модели вокруг решения
# ----------------------------------------------------------------------------------------------------------------------

def make_runtime(
    models: Sequence[str],
    *,
    capacities: Mapping[str, FallbackCapacity] | None = None,
    breakers: Mapping[str, RouteBreaker] | None = None,
) -> RuntimeState:
    # TODO: budgets = make_budgets(models) (урок 6.2); capacities=None -> make_capacities() (урок 6.4);
    #       breakers=None -> по RouteBreaker(имя) на каждую модель (урок 6.4)
    ...


def serve(
    stack: PipelineStack,
    config: RoutingConfig,
    runtime: RuntimeState,
    request: RouteRequest,
    call: Callable[[str, float | None], Any],
    *,
    mode: Mode = Mode.NORMAL,
    remaining_s: Callable[[], float] | None = None,
    feature: str | None = None,
) -> ServeResult:
    # call(model, timeout_s) — клиент модели; бросает ProviderError или встроенные исключения (урок 6.1).
    # Порядок: решение -> путь -> режим -> вызов с запасной цепочкой. Подробности каждого шага — в тексте урока 7.4.
    # TODO: 1. decision = route_safely(stack.router, request, safe_model=SAFE_MODEL) (уроки 1.4, 6.1)
    # TODO: 2. модель решения NO_MODEL или BLOCKED_MODEL -> STATUS_REFUSED без вызова модели; reason — из решения
    # TODO: 3. path = select_path(request, decision) (урок 4.1); есть path.template -> STATUS_TEMPLATE, text = шаблон,
    #          модель не вызывается; заголовок X-Path
    # TODO: 4. tier = stack.tier_of(request); md = apply_mode(decision, mode, tier, path=path.path, feature=feature,
    #          unhealthy_models=runtime.open_models()) (урок 6.3); ACTION_QUEUE -> STATUS_QUEUED, ACTION_REFUSE ->
    #          STATUS_REFUSED; notice берётся из md.notice
    # TODO: 5. chain = config.fallbacks.chain_for(md.decision.model); admit = make_admit(stack.policy, request,
    #          md.decision) (урок 6.1). relaxable = RELAXABLE из objectives, только если config.book.policy(tier).allow_relax,
    #          иначе пусто. Руководство и юристы тихо не ухудшаются: для них отклонённая запасная — пропуск, а не ослабление
    # TODO: 6. caller = RetryingCaller(call, runtime.budgets, remaining_s=remaining_s, stats=runtime.retry_stats)
    #          (урок 6.2: повторяет ОДИН слой, SDK и прокси — нет); result = call_with_cascade_guard(chain, caller,
    #          capacities=runtime.capacities, breakers=runtime.breakers, admit=admit, relaxable=relaxable,
    #          remaining_s=remaining_s) (урок 6.4: защита снаружи повторов)
    # TODO: 7. result.ok -> STATUS_OK; model = result.model; text = result.value; reason = result.reason (сегменты
    #          слева: guard, retried, failed, served_by) + ";" + md.decision.reason (пустые части без лишней «;»);
    #          если модель не основная, заголовок X-Fallback-From = chain.primary
    # TODO: 8. не ok: action = exhausted_action(result.exhausted_codes, config.fallbacks.exhausted) (урок 6.1);
    #          "queue_async" -> STATUS_QUEUED; остальное -> STATUS_REFUSED. stop_code (например, deadline_exceeded
    #          или bad_request) -> STATUS_REFUSED без очереди. В reason — сегменты цепочки + "exhausted" или "stop:..."
    # TODO: 9. заголовки всегда: X-Path, X-Mode, X-Request-Class (decision.request_class или "unknown"); X-Model — модель,
    #          которая реально ответила (не та, что выбрал маршрутизатор). Текст запроса и ответа в reason и журнал не пишутся
    # TODO: 10. serve не бросает исключений наружу: любой неожиданный сбой после маршрутизации -> STATUS_REFUSED
    #           с reason "pipeline_error" и logger.exception(...)
    ...
