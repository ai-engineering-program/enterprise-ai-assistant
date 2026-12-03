"""Стенд курса 11: детерминированная модель всей enterprise-AI-системы (staging-стенд).

Готовая инфраструктура курса (не задание). Модули курсов 1–10 в repo — скелеты с TODO, поэтому уроки
курса 11 строят свои инструменты (матрица отказов, replay, diff трейсов, цикл оптимизации, экономика,
контроллер петли, readiness) поверх этой модели, а не поверх реальных слоёв.

Что моделируется (на одном запросе, без реального времени и сети):

    API -> кэш ответов -> routing -> retrieval -> rerank -> context -> LLM (retry-слои, fallback)
        -> structured output (repair) -> каскад (эскалация малой модели) -> HITL;
    агентные задачи (job API): шаги «LLM -> инструмент» под guard-ами (max_steps, бюджет, прогресс).

Главные объекты:
    SimRequest      — запрос (тенант, класс, тема/срез, класс данных, риск, токены, время прихода).
    SystemConfig    — ручки всех слоёв (frozen; with_(), diff(), version). Фабрики staging_as_found(),
                      production_ready() (= baseline()).
    Fault           — отказ (kind, окно времени, интенсивность, тенант). Громкие дают ошибки/задержку,
                      тихие (SILENT_FAULTS) — только падение качества.
    SimSystem       — handle(request) -> Outcome; run(requests); evaluate(cases) -> RunSummary.
    Outcome         — результат: статус, правильность, модель, ретраи по слоям, задержка по этапам,
                      стоимость по компонентам, нарушения политики, трейс (Span/Trace курса 8).
    traffic(), default_golden_set(), summarize() -> RunSummary, scenario_faults(name).

Модель качества: p_correct = базовое качество (модель x класс) минус объяснимые штрафы — нехватка
контекста (бюджет), сжатие, lite-реранкер (сильнее всего на срезе regulatory), доминирование Slack,
несовпадение embedding-моделей, устаревший индекс, регрессия промпта, отсутствие retrieval в degraded
mode, плюс взаимодействие «малая модель x сжатие > 0.25» на multi_hop. Кэш ответов может отдать
устаревший ответ (чем длиннее TTL и чаще обновления среза, тем вероятнее).

Детерминизм: вся случайность берётся из (seed, request_id). Один и тот же запрос с той же
конфигурацией и отказами даёт тот же Outcome (это основа replay в уроке 4.1). Для сравнения
конфигураций используются «общие случайные числа»: правильность ответа решается одним и тем же
равномерным числом запроса, меняется только вероятность — поэтому разница двух конфигураций на одном
наборе почти не зашумлена. Дополнительно у Outcome есть p_correct (вероятность правильного ответа
на реализованном пути) — средняя p_correct даёт ожидаемую точность без шума выборки.

Все числа (цены, скорости, качество) — условные допущения курса, подобранные так, чтобы
воспроизводить истории уроков по порядку величин. Только stdlib.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from typing import Any, Optional, Protocol

from app.observability.latency import ATTR_CONTEXT_TOKENS, ATTR_STAGE
from app.observability.tracing import (
    ATTR_COST_RUB,
    ATTR_INPUT_TOKENS,
    ATTR_OUTPUT_TOKENS,
    ATTR_PROMPT_VERSION,
    ATTR_REQUEST_MODEL,
    ATTR_SPAN_KIND,
    KIND_AGENT_STEP,
    KIND_GENERATION,
    KIND_OTHER,
    KIND_REQUEST,
    KIND_RETRIEVAL,
    KIND_ROUTING,
    KIND_TOOL,
    KIND_VALIDATION,
    STATUS_ERROR,
    STATUS_OK,
    Span,
    Trace,
)
from app.scaling.spillover import (
    DATA_CLASSES,
    DATA_INTERNAL,
    DATA_PERSONAL,
    DATA_PUBLIC,
    DATA_RESTRICTED,
    LOCAL_ONLY_DATA,
)

__all__ = [
    # домен
    "TENANT_LEGAL", "TENANT_SUPPORT", "TENANT_ANALYTICS", "TENANT_OPS", "TENANTS",
    "TenantProfile", "TENANT_PROFILES",
    "REQ_SIMPLE", "REQ_RAG", "REQ_MULTI_HOP", "REQ_AGENT", "REQ_BATCH", "REQUEST_CLASSES",
    "INTERACTIVE_CLASSES", "RETRIEVAL_CLASSES",
    "SLICE_REGULATORY", "SLICE_CONTRACTS", "SLICE_PRODUCTS", "SLICE_INTERNAL_POLICY",
    "SLICE_PROCEDURES", "SLICES",
    "DATA_PUBLIC", "DATA_INTERNAL", "DATA_PERSONAL", "DATA_RESTRICTED", "DATA_CLASSES", "LOCAL_ONLY_DATA",
    "RISK_LOW", "RISK_MEDIUM", "RISK_HIGH", "RISKS",
    "SOURCE_CONFLUENCE", "SOURCE_JIRA", "SOURCE_SLACK", "SOURCE_REGULATORY", "SOURCE_CONTRACTS", "SOURCES",
    "ROUTE_LOCAL", "ROUTE_CLOUD", "ROUTE_NONE",
    "MODEL_LOCAL_SMALL", "MODEL_LOCAL_LARGE", "MODEL_CLOUD_LARGE", "ModelSpec", "MODELS",
    "GPU_TARGET_UTILIZATION", "REVIEW_COST_RUB", "TOOL_CALL_RUB",
    "RERANKER_FULL", "RERANKER_LITE", "LAYOUT_STATIC_FIRST", "LAYOUT_DYNAMIC_FIRST",
    "GUARD_IDENTICAL", "GUARD_PROGRESS",
    "FLAG_RESPONSE_CACHE", "FLAG_RERANK", "FLAG_HITL", "FLAG_AGENTS", "DEFAULT_FLAGS",
    "LAYER_ROUTING", "LAYER_STRUCTURED", "LAYER_RELIABILITY", "RETRY_LAYERS",
    "PURPOSE_ANSWER", "PURPOSE_RETRY", "PURPOSE_REPAIR", "PURPOSE_FALLBACK", "PURPOSE_AGENT_STEP",
    "PURPOSE_ESCALATION",
    "STATUS_OK_", "STATUS_ERROR_", "STATUS_TIMEOUT", "STATUS_REJECTED", "STATUSES",
    "ERR_PROVIDER", "ERR_TIMEOUT", "ERR_LOCAL_UNAVAILABLE", "ERR_MALFORMED_JSON", "ERR_RETRIEVAL_DOWN",
    "ERR_POLICY_BLOCKED", "ERR_AGENTS_DISABLED", "ERR_AGENT_MAX_STEPS", "ERR_AGENT_BUDGET",
    "ERR_AGENT_LOOP_GUARD",
    "COST_LLM", "COST_EMBEDDINGS", "COST_RERANK", "COST_RETRIES_REPAIR", "COST_GPU", "COST_HUMAN_REVIEW",
    "COST_TOOLS", "COST_COMPONENTS",
    # трейсы
    "STAGE_API", "STAGE_CACHE", "STAGE_ROUTING", "STAGE_RETRIEVAL", "STAGE_RERANK", "STAGE_CONTEXT",
    "STAGE_LLM", "STAGE_QUEUE", "STAGE_PREFILL", "STAGE_DECODE", "STAGE_STRUCTURED", "STAGE_AGENT",
    "STAGE_AGENT_STEP", "STAGE_TOOL", "STAGE_HITL", "STAGE_BACKOFF",
    "ATTR_STAGE", "ATTR_SPAN_KIND", "ATTR_REQUEST_MODEL", "ATTR_INPUT_TOKENS", "ATTR_OUTPUT_TOKENS",
    "ATTR_COST_RUB", "ATTR_PROMPT_VERSION", "ATTR_CONTEXT_TOKENS",
    "ATTR_REQUEST_ID", "ATTR_TENANT", "ATTR_REQUEST_CLASS", "ATTR_SLICE", "ATTR_DATA_CLASS", "ATTR_ROUTE",
    "ATTR_ROUTING_COMPLEXITY", "ATTR_ROUTING_DECISION", "ATTR_ATTEMPT", "ATTR_RETRY_LAYER",
    "ATTR_LLM_PURPOSE", "ATTR_LLM_OUTCOME", "ATTR_CACHE_HIT", "ATTR_PREFIX_CACHE_HIT", "ATTR_SOURCES",
    "ATTR_TOP_SOURCE", "ATTR_RERANKER", "ATTR_CONFIG_VERSION", "ATTR_INDEX_VERSION",
    "ATTR_EMBEDDING_MODEL", "ATTR_DEGRADED", "ATTR_ERROR_KIND", "ATTR_AGENT_STEP", "ATTR_TOOL_NAME",
    "ATTR_ACTIVE_FAULTS", "ATTR_WASTED_TOKENS", "ATTR_POLICY_VIOLATION", "ATTR_NEEDS_REVIEW",
    "ATTR_QUEUE_WAIT_S", "ATTR_STATUS",
    # отказы
    "FAULT_PROVIDER_ERRORS", "FAULT_PROVIDER_TIMEOUT", "FAULT_LOCAL_GPU_OOM", "FAULT_VECTOR_DB_DOWN",
    "FAULT_INDEX_STALE", "FAULT_EMBEDDING_MISMATCH", "FAULT_SOURCE_WEIGHT_DRIFT", "FAULT_MALFORMED_JSON",
    "FAULT_PROMPT_REGRESSION", "FAULT_AGENT_PAGINATION_LOOP", "FAULT_REVIEW_BACKLOG",
    "FAULT_KINDS", "LOUD_FAULTS", "SILENT_FAULTS", "FAULT_LAYER", "Fault",
    "SCENARIOS", "scenario_faults",
    # запросы и конфигурация
    "SimRequest", "EvalCase", "RateProfileLike", "ConstantRate", "traffic", "default_golden_set",
    "GOLDEN_SLICE_QUOTAS",
    "SystemConfig", "staging_as_found", "production_ready", "baseline",
    # система
    "Outcome", "RunSummary", "EvalSummary", "SimSystem", "summarize", "percentile",
    "is_local_only",
]

# ============================================================================ домен

TENANT_LEGAL = "legal"            # юридический департамент: данные не покидают периметр, высокий риск
TENANT_SUPPORT = "support"        # клиентская поддержка: основной интерактивный поток
TENANT_ANALYTICS = "analytics"    # аналитики: агентные и пакетные задачи (40 тыс. задач в Jira)
TENANT_OPS = "operations"         # операционный блок: процедуры и внутренние политики
TENANTS = (TENANT_LEGAL, TENANT_SUPPORT, TENANT_ANALYTICS, TENANT_OPS)

REQ_SIMPLE = "simple"          # короткий вопрос без retrieval (FAQ, справка)
REQ_RAG = "rag"                # вопрос по документам: один проход retrieval
REQ_MULTI_HOP = "multi_hop"    # вопрос, связывающий несколько документов: два прохода retrieval
REQ_AGENT = "agent"            # агентная задача через job API: шаги «LLM -> инструмент»
REQ_BATCH = "batch"            # пакетная задача через job API (сводки, извлечение по схеме)
REQUEST_CLASSES = (REQ_SIMPLE, REQ_RAG, REQ_MULTI_HOP, REQ_AGENT, REQ_BATCH)
INTERACTIVE_CLASSES = (REQ_SIMPLE, REQ_RAG, REQ_MULTI_HOP)   # человек ждёт ответ: действует api_deadline_s
RETRIEVAL_CLASSES = (REQ_RAG, REQ_MULTI_HOP, REQ_BATCH)       # идут через vector DB, rerank и context
STRICT_SCHEMA_CLASSES = (REQ_AGENT, REQ_BATCH)                # нужна строгая JSON-схема (tool calls, извлечение)
CACHEABLE_CLASSES = (REQ_SIMPLE, REQ_RAG, REQ_MULTI_HOP)

SLICE_REGULATORY = "regulatory"            # регуляторные документы и нормативы
SLICE_CONTRACTS = "contracts"              # договоры
SLICE_PRODUCTS = "products"                # продукты и тарифы
SLICE_INTERNAL_POLICY = "internal_policy"  # внутренние политики
SLICE_PROCEDURES = "procedures"            # операционные процедуры
SLICES = (SLICE_REGULATORY, SLICE_CONTRACTS, SLICE_PRODUCTS, SLICE_INTERNAL_POLICY, SLICE_PROCEDURES)

RISK_LOW = "low"
RISK_MEDIUM = "medium"
RISK_HIGH = "high"
RISKS = (RISK_LOW, RISK_MEDIUM, RISK_HIGH)

SOURCE_CONFLUENCE = "confluence"
SOURCE_JIRA = "jira"
SOURCE_SLACK = "slack"
SOURCE_REGULATORY = "regulatory_docs"
SOURCE_CONTRACTS = "contracts_repo"
SOURCES = (SOURCE_CONFLUENCE, SOURCE_JIRA, SOURCE_SLACK, SOURCE_REGULATORY, SOURCE_CONTRACTS)

# Основной («авторитетный») источник каждого среза и источники, которые retrieval добавляет рядом.
_SLICE_SOURCES = {
    SLICE_REGULATORY: (SOURCE_REGULATORY, SOURCE_CONFLUENCE, SOURCE_SLACK),
    SLICE_CONTRACTS: (SOURCE_CONTRACTS, SOURCE_JIRA, SOURCE_SLACK),
    SLICE_PRODUCTS: (SOURCE_CONFLUENCE, SOURCE_JIRA, SOURCE_SLACK),
    SLICE_INTERNAL_POLICY: (SOURCE_CONFLUENCE, SOURCE_SLACK, SOURCE_JIRA),
    SLICE_PROCEDURES: (SOURCE_CONFLUENCE, SOURCE_JIRA, SOURCE_SLACK),
}


@dataclass(frozen=True)
class TenantProfile:
    """Профиль тенанта: политика данных, базовый риск и микс трафика (доли в сумме дают 1)."""

    name: str
    title: str
    local_only: bool                       # договор запрещает передачу данных за периметр
    base_risk: str
    traffic_share: float                   # доля тенанта в общем потоке
    class_mix: tuple[tuple[str, float], ...]
    slice_mix: tuple[tuple[str, float], ...]
    data_mix: tuple[tuple[str, float], ...]
    users: int                             # сколько разных пользователей генерирует поток


TENANT_PROFILES: dict[str, TenantProfile] = {
    TENANT_LEGAL: TenantProfile(
        TENANT_LEGAL, "Юридический департамент", True, RISK_HIGH, 0.15,
        ((REQ_SIMPLE, 0.15), (REQ_RAG, 0.45), (REQ_MULTI_HOP, 0.30), (REQ_AGENT, 0.05), (REQ_BATCH, 0.05)),
        ((SLICE_REGULATORY, 0.45), (SLICE_CONTRACTS, 0.40), (SLICE_INTERNAL_POLICY, 0.15)),
        ((DATA_RESTRICTED, 0.6), (DATA_INTERNAL, 0.4)),
        300,
    ),
    TENANT_SUPPORT: TenantProfile(
        TENANT_SUPPORT, "Клиентская поддержка", False, RISK_MEDIUM, 0.50,
        ((REQ_SIMPLE, 0.40), (REQ_RAG, 0.42), (REQ_MULTI_HOP, 0.13), (REQ_AGENT, 0.05)),
        ((SLICE_PRODUCTS, 0.55), (SLICE_REGULATORY, 0.15), (SLICE_INTERNAL_POLICY, 0.10), (SLICE_PROCEDURES, 0.20)),
        ((DATA_PERSONAL, 0.25), (DATA_INTERNAL, 0.45), (DATA_PUBLIC, 0.30)),
        6000,
    ),
    TENANT_ANALYTICS: TenantProfile(
        TENANT_ANALYTICS, "Аналитики", False, RISK_MEDIUM, 0.15,
        ((REQ_SIMPLE, 0.10), (REQ_RAG, 0.25), (REQ_MULTI_HOP, 0.20), (REQ_AGENT, 0.30), (REQ_BATCH, 0.15)),
        ((SLICE_CONTRACTS, 0.30), (SLICE_PRODUCTS, 0.30), (SLICE_REGULATORY, 0.20), (SLICE_PROCEDURES, 0.20)),
        ((DATA_INTERNAL, 0.9), (DATA_PUBLIC, 0.1)),
        400,
    ),
    TENANT_OPS: TenantProfile(
        TENANT_OPS, "Операционный блок", False, RISK_LOW, 0.20,
        ((REQ_SIMPLE, 0.35), (REQ_RAG, 0.40), (REQ_MULTI_HOP, 0.15), (REQ_AGENT, 0.05), (REQ_BATCH, 0.05)),
        ((SLICE_PROCEDURES, 0.50), (SLICE_INTERNAL_POLICY, 0.30), (SLICE_REGULATORY, 0.20)),
        ((DATA_INTERNAL, 0.8), (DATA_PERSONAL, 0.2)),
        2000,
    ),
}


def is_local_only(tenant: str, data_class: str) -> bool:
    """Запрос нельзя отдавать за периметр: тенант с политикой local_only или класс данных из LOCAL_ONLY_DATA."""
    profile = TENANT_PROFILES.get(tenant)
    return bool(profile and profile.local_only) or data_class in LOCAL_ONLY_DATA


# ---------------------------------------------------------------------------- модели

ROUTE_LOCAL = "local"    # свои GPU (vLLM)
ROUTE_CLOUD = "cloud"    # облачный провайдер
ROUTE_NONE = "none"      # для fallback_route: запасного маршрута нет

MODEL_LOCAL_SMALL = "local-small-8b"
MODEL_LOCAL_LARGE = "local-large-70b"
MODEL_CLOUD_LARGE = "cloud-large"


@dataclass(frozen=True)
class ModelSpec:
    """Модель и её условные характеристики.

    Деньги: облачная модель — ₽ за 1k токенов; локальная — ₽ за час занятой GPU-группы
    (gpu_rub_per_hour), занятость считается по gpu_prefill_tps / gpu_decode_tps (пропускная
    способность группы при батчинге). Задержка одного запроса: ttft_base_s + prefill_tokens / prefill_tps,
    затем out_tokens / decode_tps.
    """

    name: str
    route: str
    rub_per_1k_in: float
    rub_per_1k_out: float
    gpu_rub_per_hour: float
    gpu_prefill_tps: float
    gpu_decode_tps: float
    context_limit: int
    ttft_base_s: float
    prefill_tps: float
    decode_tps: float
    error_rate: float            # доля транзиентных ошибок без отказов
    malformed_rate: float        # доля битого JSON без отказов
    quality: tuple[tuple[str, float], ...]   # базовая вероятность правильного ответа по классу запроса

    def quality_for(self, request_class: str) -> float:
        for cls, value in self.quality:
            if cls == request_class:
                return value
        raise KeyError(request_class)

    @property
    def is_local(self) -> bool:
        return self.route == ROUTE_LOCAL


MODELS: dict[str, ModelSpec] = {
    MODEL_LOCAL_SMALL: ModelSpec(
        MODEL_LOCAL_SMALL, ROUTE_LOCAL, 0.0, 0.0, 2000.0, 9000.0, 400.0, 16384, 0.04, 14000.0, 240.0,
        0.004, 0.10,
        ((REQ_SIMPLE, 0.93), (REQ_RAG, 0.87), (REQ_MULTI_HOP, 0.82), (REQ_AGENT, 0.62), (REQ_BATCH, 0.84)),
    ),
    MODEL_LOCAL_LARGE: ModelSpec(
        MODEL_LOCAL_LARGE, ROUTE_LOCAL, 0.0, 0.0, 6000.0, 6000.0, 240.0, 32768, 0.08, 8000.0, 150.0,
        0.004, 0.06,
        ((REQ_SIMPLE, 0.96), (REQ_RAG, 0.93), (REQ_MULTI_HOP, 0.88), (REQ_AGENT, 0.86), (REQ_BATCH, 0.92)),
    ),
    MODEL_CLOUD_LARGE: ModelSpec(
        MODEL_CLOUD_LARGE, ROUTE_CLOUD, 0.8, 2.4, 0.0, 0.0, 0.0, 131072, 0.20, 10000.0, 200.0,
        0.02, 0.05,
        ((REQ_SIMPLE, 0.97), (REQ_RAG, 0.94), (REQ_MULTI_HOP, 0.90), (REQ_AGENT, 0.89), (REQ_BATCH, 0.93)),
    ),
}

GPU_TARGET_UTILIZATION = 0.2       # средняя загрузка локального флота (флот держат под пик и под local_only)
CLOUD_CACHED_INPUT_DISCOUNT = 0.5  # провайдер берёт половину цены за входные токены из prompt cache
REVIEW_COST_RUB = 110.0            # одна ручная проверка ответа
TOOL_CALL_RUB = 0.02               # один вызов инструмента агента (API Jira/Confluence)
EMBED_RUB_PER_HOP = 0.24           # эмбеддинг запроса + амортизация индексации, на один проход retrieval
RERANK_RUB = {"full": 0.34, "lite": 0.1}

# ------------------------------------------------------------- значения ручек конфигурации

RERANKER_FULL = "full"
RERANKER_LITE = "lite"
LAYOUT_STATIC_FIRST = "static_first"    # статичный системный промпт в начале: префикс общий -> prefix cache
LAYOUT_DYNAMIC_FIRST = "dynamic_first"  # дата/тенант в начале: префикс уникален -> prefix cache почти не попадает
GUARD_IDENTICAL = "identical"           # loop guard ловит только идентичные вызовы инструмента
GUARD_PROGRESS = "progress"             # loop guard по отсутствию прогресса (окно шагов без нового результата)

FLAG_RESPONSE_CACHE = "response_cache"
FLAG_RERANK = "rerank"
FLAG_HITL = "hitl"
FLAG_AGENTS = "agents"
DEFAULT_FLAGS = frozenset({FLAG_RESPONSE_CACHE, FLAG_RERANK, FLAG_HITL, FLAG_AGENTS})

LAYER_ROUTING = "routing"
LAYER_STRUCTURED = "structured"
LAYER_RELIABILITY = "reliability"
RETRY_LAYERS = (LAYER_ROUTING, LAYER_STRUCTURED, LAYER_RELIABILITY)

PURPOSE_ANSWER = "answer"          # первый вызов за ответом
PURPOSE_RETRY = "retry"            # повтор после ошибки/таймаута (слой — ATTR_RETRY_LAYER)
PURPOSE_REPAIR = "repair"          # repair битого JSON (structured output)
PURPOSE_FALLBACK = "fallback"      # запасная модель reliability-слоя
PURPOSE_AGENT_STEP = "agent_step"  # шаг агента
PURPOSE_ESCALATION = "escalation"  # каскад: неуверенный ответ малой модели перегенерируется большой

# Статусы Outcome. Имена с подчёркиванием, чтобы не путать со статусами span (STATUS_OK/STATUS_ERROR).
STATUS_OK_ = "ok"
STATUS_ERROR_ = "error"
STATUS_TIMEOUT = "timeout"     # пользователь не дождался: истёк api_deadline_s (job_deadline_s для задач)
STATUS_REJECTED = "rejected"   # система сознательно отказала (политика данных, выключенный флаг)
STATUSES = (STATUS_OK_, STATUS_ERROR_, STATUS_TIMEOUT, STATUS_REJECTED)

ERR_PROVIDER = "provider_error"
ERR_TIMEOUT = "timeout"
ERR_LOCAL_UNAVAILABLE = "local_unavailable"
ERR_MALFORMED_JSON = "malformed_json"
ERR_RETRIEVAL_DOWN = "retrieval_down"
ERR_POLICY_BLOCKED = "policy_blocked"
ERR_AGENTS_DISABLED = "agents_disabled"
ERR_AGENT_MAX_STEPS = "agent_max_steps"
ERR_AGENT_BUDGET = "agent_budget"
ERR_AGENT_LOOP_GUARD = "agent_loop_guard"

COST_LLM = "llm"                      # токены облака + занятые GPU на полезных вызовах
COST_EMBEDDINGS = "embeddings"
COST_RERANK = "rerank"
COST_RETRIES_REPAIR = "retries_repair"  # повторы, repair, fallback, каскад-эскалации (скрытые затраты)
COST_GPU = "gpu"                      # простаивающие GPU локального inference (доля оплаченного простоя)
COST_HUMAN_REVIEW = "human_review"
COST_TOOLS = "tools"
COST_COMPONENTS = (COST_LLM, COST_EMBEDDINGS, COST_RERANK, COST_RETRIES_REPAIR, COST_GPU,
                   COST_HUMAN_REVIEW, COST_TOOLS)

# ------------------------------------------------------------------ этапы и атрибуты трейсов

STAGE_API = "api"
STAGE_CACHE = "cache"
STAGE_ROUTING = "routing"
STAGE_RETRIEVAL = "retrieval"
STAGE_RERANK = "rerank"
STAGE_CONTEXT = "context"
STAGE_LLM = "llm"
STAGE_QUEUE = "queue"
STAGE_PREFILL = "prefill"
STAGE_DECODE = "decode"
STAGE_STRUCTURED = "structured"
STAGE_AGENT = "agent"
STAGE_AGENT_STEP = "agent_step"
STAGE_TOOL = "tool"
STAGE_HITL = "hitl"
STAGE_BACKOFF = "backoff"   # пауза между повторами: только в Outcome.stage_latency, отдельного span нет

ATTR_REQUEST_ID = "app.request.id"
ATTR_TENANT = "app.tenant.id"                   # = app.observability.usage.ATTR_TENANT и telemetry.ATTR_TENANT
ATTR_REQUEST_CLASS = "app.request.class"
ATTR_SLICE = "app.request.slice"
ATTR_DATA_CLASS = "app.data.class"
ATTR_ROUTE = "app.route"                         # local / cloud
ATTR_ROUTING_COMPLEXITY = "app.routing.complexity"
ATTR_ROUTING_DECISION = "app.routing.decision"   # выбранная модель
ATTR_ATTEMPT = "app.llm.attempt"                 # номер вызова LLM в запросе (1, 2, ...)
ATTR_RETRY_LAYER = "app.retry.layer"             # какой слой инициировал повтор (routing/structured/reliability)
ATTR_LLM_PURPOSE = "app.llm.purpose"             # answer / retry / repair / fallback / agent_step
ATTR_LLM_OUTCOME = "app.llm.outcome"             # ok / error / timeout / malformed
ATTR_CACHE_HIT = "app.cache.hit"
ATTR_PREFIX_CACHE_HIT = "app.prefix_cache_hit"    # = telemetry.ATTR_PREFIX_CACHE_HIT
ATTR_SOURCES = "app.retrieval.sources"           # строка "a,b,c"
ATTR_TOP_SOURCE = "app.retrieval.top_source"
ATTR_RERANKER = "app.rerank.model"
ATTR_CONFIG_VERSION = "app.config.version"
ATTR_INDEX_VERSION = "app.index.version"
ATTR_EMBEDDING_MODEL = "app.embedding.model"
ATTR_DEGRADED = "app.degraded"
ATTR_ERROR_KIND = "app.error.kind"
ATTR_AGENT_STEP = "app.agent.step"
ATTR_TOOL_NAME = "app.tool.name"
ATTR_ACTIVE_FAULTS = "app.faults"                # строка "kind,kind" (на корневом span)
ATTR_WASTED_TOKENS = "app.tokens.wasted"
ATTR_POLICY_VIOLATION = "app.policy.violation"
ATTR_NEEDS_REVIEW = "app.hitl.needs_review"
ATTR_QUEUE_WAIT_S = "app.queue.wait_s"
ATTR_STATUS = "app.status"

# ============================================================================== отказы

FAULT_PROVIDER_ERRORS = "provider_errors"            # 429/5xx облачного провайдера (доля = intensity)
FAULT_PROVIDER_TIMEOUT = "provider_timeout"          # провайдер «висит»: + intensity * 55 с к вызову
FAULT_LOCAL_GPU_OOM = "local_gpu_oom"                # реплика vLLM недоступна / OOM (доля = intensity)
FAULT_VECTOR_DB_DOWN = "vector_db_down"              # retrieval недоступен (доля запросов = intensity)
FAULT_INDEX_STALE = "index_stale"                    # документы обновились, индекс нет (тихий)
FAULT_EMBEDDING_MISMATCH = "embedding_mismatch"      # индекс собран другой embedding-моделью (тихий)
FAULT_SOURCE_WEIGHT_DRIFT = "source_weight_drift"    # Slack перевешивает Confluence (тихий)
FAULT_MALFORMED_JSON = "malformed_json"              # + intensity * 0.4 к доле битого JSON
FAULT_PROMPT_REGRESSION = "prompt_regression"        # регрессия промпта (тихий)
FAULT_AGENT_PAGINATION_LOOP = "agent_pagination_loop"  # инструмент отдаёт «есть ещё» с новым курсором
FAULT_REVIEW_BACKLOG = "review_backlog"              # очередь ручной проверки: + intensity * 6 ч ожидания

FAULT_KINDS = (
    FAULT_PROVIDER_ERRORS, FAULT_PROVIDER_TIMEOUT, FAULT_LOCAL_GPU_OOM, FAULT_VECTOR_DB_DOWN,
    FAULT_INDEX_STALE, FAULT_EMBEDDING_MISMATCH, FAULT_SOURCE_WEIGHT_DRIFT, FAULT_MALFORMED_JSON,
    FAULT_PROMPT_REGRESSION, FAULT_AGENT_PAGINATION_LOOP, FAULT_REVIEW_BACKLOG,
)
SILENT_FAULTS = frozenset({FAULT_INDEX_STALE, FAULT_EMBEDDING_MISMATCH, FAULT_SOURCE_WEIGHT_DRIFT,
                           FAULT_PROMPT_REGRESSION})
LOUD_FAULTS = frozenset(FAULT_KINDS) - SILENT_FAULTS
# Слой системы, в котором возникает отказ (для матрицы отказов урока 3.1).
FAULT_LAYER = {
    FAULT_PROVIDER_ERRORS: "llm",
    FAULT_PROVIDER_TIMEOUT: "llm",
    FAULT_LOCAL_GPU_OOM: "inference",
    FAULT_VECTOR_DB_DOWN: "index",
    FAULT_INDEX_STALE: "index",
    FAULT_EMBEDDING_MISMATCH: "index",
    FAULT_SOURCE_WEIGHT_DRIFT: "context_sources",
    FAULT_MALFORMED_JSON: "structured",
    FAULT_PROMPT_REGRESSION: "prompt",
    FAULT_AGENT_PAGINATION_LOOP: "agents",
    FAULT_REVIEW_BACKLOG: "hitl",
}


@dataclass(frozen=True)
class Fault:
    """Отказ, активный на полуинтервале [start_s, end_s) для тенанта tenant (None — для всех)."""

    kind: str
    start_s: float = 0.0
    end_s: float = math.inf
    intensity: float = 1.0
    tenant: Optional[str] = None

    def __post_init__(self) -> None:
        if self.kind not in FAULT_KINDS:
            raise ValueError(f"unknown fault kind: {self.kind!r}")
        if not (0.0 <= self.intensity <= 1.0):
            raise ValueError("intensity must be in [0, 1]")
        if self.end_s < self.start_s:
            raise ValueError("end_s < start_s")
        if self.tenant is not None and self.tenant not in TENANTS:
            raise ValueError(f"unknown tenant: {self.tenant!r}")

    @property
    def silent(self) -> bool:
        return self.kind in SILENT_FAULTS

    def active(self, t_s: float, tenant: Optional[str] = None) -> bool:
        if not (self.start_s <= t_s < self.end_s):
            return False
        return self.tenant is None or tenant is None or self.tenant == tenant


# Сценарии из историй уроков: имя -> (описание, отказы).
SCENARIOS: dict[str, tuple[str, tuple[Fault, ...]]] = {
    "provider_outage": ("1.1: провайдер LLM отвечает 429/5xx на каждый вызов",
                        (Fault(FAULT_PROVIDER_ERRORS),)),
    "slow_provider": ("1.3: провайдер отвечает, но очень медленно (вызов ~57 с)",
                      (Fault(FAULT_PROVIDER_TIMEOUT),)),
    "game_day_1": ("3.1: vector DB недоступна",
                   (Fault(FAULT_VECTOR_DB_DOWN),)),
    "game_day_2": ("3.2: облачный провайдер отвечает 429 на половину вызовов (пик трафика задаётся профилем)",
                   (Fault(FAULT_PROVIDER_ERRORS, intensity=0.5),)),
    "game_day_3": ("3.3: индекс старой embedding-моделью и вес Slack поднят — без ошибок",
                   (Fault(FAULT_EMBEDDING_MISMATCH), Fault(FAULT_SOURCE_WEIGHT_DRIFT))),
    "stale_index": ("4.1: индекс собран неделей раньше, документы обновились",
                    (Fault(FAULT_INDEX_STALE),)),
    "pagination_loop": ("4.3: инструмент поиска задач Jira у аналитиков бесконечно отдаёт «есть ещё»",
                        (Fault(FAULT_AGENT_PAGINATION_LOOP, tenant=TENANT_ANALYTICS),)),
    "monday_backlog": ("7.1: после загрузки регуляторных документов очередь ручной проверки переполнена",
                       (Fault(FAULT_REVIEW_BACKLOG), Fault(FAULT_INDEX_STALE, intensity=0.5))),
    "gpu_oom": ("3.1: реплики локального inference падают по OOM",
                (Fault(FAULT_LOCAL_GPU_OOM),)),
    "malformed_json": ("3.1: провайдер начал возвращать битый JSON",
                       (Fault(FAULT_MALFORMED_JSON),)),
}


def scenario_faults(name: str, *, start_s: float = 0.0, end_s: float = math.inf) -> tuple[Fault, ...]:
    """Отказы сценария из SCENARIOS, сдвинутые в окно [start_s, end_s). Неизвестное имя -> KeyError."""
    _, faults = SCENARIOS[name]
    return tuple(replace(f, start_s=start_s, end_s=end_s) for f in faults)


# ============================================================================= запросы


@dataclass(frozen=True)
class SimRequest:
    """Запрос к системе. complexity — оценка сложности для routing (None: стенд выведет из request_id)."""

    request_id: str
    tenant: str
    user_id: str
    request_class: str
    topic: str
    data_class: str
    risk: str
    prompt_tokens: int
    arrival_s: float = 0.0
    question_id: Optional[str] = None
    complexity: Optional[float] = None

    def __post_init__(self) -> None:
        if self.tenant not in TENANTS:
            raise ValueError(f"unknown tenant: {self.tenant!r}")
        if self.request_class not in REQUEST_CLASSES:
            raise ValueError(f"unknown request_class: {self.request_class!r}")
        if self.topic not in SLICES:
            raise ValueError(f"unknown topic: {self.topic!r}")
        if self.data_class not in DATA_CLASSES:
            raise ValueError(f"unknown data_class: {self.data_class!r}")
        if self.risk not in RISKS:
            raise ValueError(f"unknown risk: {self.risk!r}")
        if self.prompt_tokens < 1:
            raise ValueError("prompt_tokens must be >= 1")
        if self.complexity is not None and not (0.0 <= self.complexity <= 1.0):
            raise ValueError("complexity must be in [0, 1]")

    @property
    def slice(self) -> str:
        return self.topic

    @property
    def local_only(self) -> bool:
        return is_local_only(self.tenant, self.data_class)

    @property
    def interactive(self) -> bool:
        return self.request_class in INTERACTIVE_CLASSES


@dataclass(frozen=True)
class EvalCase:
    """Кейс golden set: запрос и его срез. Правильность решает модель качества стенда, а не текст."""

    case_id: str
    request: SimRequest

    @property
    def slice(self) -> str:
        return self.request.topic

    @property
    def request_class(self) -> str:
        return self.request.request_class

    @property
    def tenant(self) -> str:
        return self.request.tenant


class RateProfileLike(Protocol):
    """Профиль интенсивности: подходят surge_model.TrafficProfile и autoscaler.BurstProfile."""

    def rate_at(self, t_s: float) -> float: ...


@dataclass(frozen=True)
class ConstantRate:
    rps: float

    def rate_at(self, t_s: float) -> float:
        return self.rps


_PROMPT_TOKENS = {
    REQ_SIMPLE: (40, 120), REQ_RAG: (60, 200), REQ_MULTI_HOP: (120, 300),
    REQ_AGENT: (150, 400), REQ_BATCH: (300, 800),
}


def _pick(rng: random.Random, mix: Sequence[tuple[str, float]]) -> str:
    u = rng.random() * sum(w for _, w in mix)
    acc = 0.0
    for value, weight in mix:
        acc += weight
        if u < acc:
            return value
    return mix[-1][0]


def _risk_for(profile: TenantProfile, topic: str) -> str:
    if profile.base_risk == RISK_HIGH:
        return RISK_HIGH
    if topic == SLICE_REGULATORY:
        return RISK_HIGH if profile.base_risk == RISK_MEDIUM else RISK_MEDIUM
    return profile.base_risk


def _make_request(rng: random.Random, request_id: str, arrival_s: float, tenant: Optional[str] = None,
                  request_class: Optional[str] = None, topic: Optional[str] = None,
                  tenant_mix: Optional[Sequence[tuple[str, float]]] = None) -> SimRequest:
    if tenant is None:
        tenant = _pick(rng, tenant_mix or tuple((t, TENANT_PROFILES[t].traffic_share) for t in TENANTS))
    profile = TENANT_PROFILES[tenant]
    request_class = request_class or _pick(rng, profile.class_mix)
    topic = topic or _pick(rng, profile.slice_mix)
    data_class = _pick(rng, profile.data_mix)
    lo, hi = _PROMPT_TOKENS[request_class]
    return SimRequest(
        request_id=request_id,
        tenant=tenant,
        user_id=f"{tenant}-u{rng.randrange(profile.users):05d}",
        request_class=request_class,
        topic=topic,
        data_class=data_class,
        risk=_risk_for(profile, topic),
        prompt_tokens=rng.randint(lo, hi),
        arrival_s=round(arrival_s, 6),
    )


def traffic(
    n: Optional[int] = None,
    *,
    duration_s: Optional[float] = None,
    rps: float = 5.0,
    profile: Optional[RateProfileLike] = None,
    seed: int = 0,
    start_s: float = 0.0,
    tenant_mix: Optional[Mapping[str, float]] = None,
    prefix: str = "r",
) -> list[SimRequest]:
    """Поток запросов: пуассоновские приходы с интенсивностью profile.rate_at(t) (или константой rps).

    Задайте n (число запросов) и/или duration_s (окно от start_s). tenant_mix переопределяет доли тенантов.
    Идентификаторы: f"{prefix}-{seed}-{i:06d}". Детерминировано по seed.
    """
    if n is None and duration_s is None:
        raise ValueError("set n or duration_s")
    rate = profile if profile is not None else ConstantRate(rps)
    rng = random.Random(f"traffic:{seed}")
    mix = tuple(tenant_mix.items()) if tenant_mix else None
    out: list[SimRequest] = []
    t = start_s
    end = start_s + duration_s if duration_s is not None else math.inf
    while n is None or len(out) < n:
        r = rate.rate_at(t)
        if r <= 0:
            t += 1.0
            if t >= end:
                break
            continue
        t += rng.expovariate(r)
        if t >= end:
            break
        out.append(_make_request(rng, f"{prefix}-{seed}-{len(out):06d}", t, tenant_mix=mix))
    return out


GOLDEN_SLICE_QUOTAS = ((SLICE_PRODUCTS, 0.30), (SLICE_PROCEDURES, 0.22), (SLICE_INTERNAL_POLICY, 0.18),
                       (SLICE_CONTRACTS, 0.16), (SLICE_REGULATORY, 0.14))


def default_golden_set(n: int = 500, *, seed: int = 17) -> list[EvalCase]:
    """Golden set: n кейсов со срезами (тема), классами и тенантами; batch-задач в нём нет.

    Квоты срезов — GOLDEN_SLICE_QUOTAS (при n=500: products 150, procedures 110, internal_policy 90,
    contracts 80, regulatory 70). Тенант кейса выбирается среди тех, у кого есть этот срез
    (вес = доля тенанта в трафике x доля среза у тенанта), класс — по миксу тенанта.
    Все кейсы приходят в момент 0 (arrival_s=0), question_id = case_id = "gs-0000"...
    """
    if n < len(SLICES):
        raise ValueError("n too small")
    rng = random.Random(f"golden:{seed}")
    plan: list[str] = []
    for slice_name, share in GOLDEN_SLICE_QUOTAS:
        plan += [slice_name] * int(round(n * share))
    plan = (plan + [SLICE_PRODUCTS] * n)[:n]
    rng.shuffle(plan)
    cases: list[EvalCase] = []
    for i, topic in enumerate(plan):
        case_id = f"gs-{i:04d}"
        tenant_mix = tuple((t, TENANT_PROFILES[t].traffic_share * dict(TENANT_PROFILES[t].slice_mix).get(topic, 0.0))
                           for t in TENANTS)
        tenant = _pick(rng, tuple((t, w) for t, w in tenant_mix if w > 0))
        classes = tuple((c, w) for c, w in TENANT_PROFILES[tenant].class_mix if c != REQ_BATCH)
        req = _make_request(rng, case_id, 0.0, tenant=tenant, request_class=_pick(rng, classes), topic=topic)
        cases.append(EvalCase(case_id, replace(req, question_id=case_id)))
    return cases


# ========================================================================== конфигурация


def _freeze_weights(value: Any) -> tuple[tuple[str, float], ...]:
    items = dict(value)
    for name, w in items.items():
        if name not in SOURCES:
            raise ValueError(f"unknown source: {name!r}")
        if w < 0:
            raise ValueError("source weight must be >= 0")
    return tuple(sorted((k, float(v)) for k, v in items.items()))


_DEFAULT_WEIGHTS = ((SOURCE_CONFLUENCE, 1.0), (SOURCE_CONTRACTS, 1.0), (SOURCE_JIRA, 0.7),
                    (SOURCE_REGULATORY, 1.2), (SOURCE_SLACK, 0.3))


@dataclass(frozen=True)
class SystemConfig:
    """Ручки всех слоёв системы. Значения по умолчанию = исправленная production-конфигурация.

    Изменение: cfg.with_(compression=0.4) (или dataclasses.replace). source_weights и feature_flags
    можно передавать dict / set — они нормализуются. name не входит ни в version, ни в diff.
    """

    name: str = "custom"
    # routing (курс 5)
    routing_threshold: float = 0.45        # complexity < порога -> малая локальная модель
    large_model: str = MODEL_CLOUD_LARGE   # куда идут сложные запросы без ограничений политики данных
    schema_aware_routing: bool = True      # routing учитывает, что strict JSON-схему малая модель держит плохо
    escalation: bool = True                # каскад: неуверенный ответ малой модели перегенерирует большая
    data_policy_check: bool = True         # единая проверка политики данных перед ЛЮБЫМ вызовом облака
    # context (курс 4)
    context_budget_tokens: int = 6000
    compression: float = 0.2               # доля токенов контекста, убираемая сжатием (0..0.9)
    # retrieval и источники (курсы 2–4)
    reranker: str = RERANKER_FULL
    source_weights: tuple[tuple[str, float], ...] = _DEFAULT_WEIGHTS
    index_version: str = "idx-2026-11-28"
    embedding_model_index: str = "emb-v3"  # какой моделью построен индекс
    embedding_model_query: str = "emb-v3"  # какой моделью кодируется запрос
    # кэш и промпт (курсы 6, 10)
    cache_ttl_s: float = 1800.0
    prompt_layout: str = LAYOUT_STATIC_FIRST
    prompt_version: str = "prompt-v12"
    # повторы (курсы 5, 6, 9): attempts = максимум попыток слоя (1 = без повторов)
    routing_attempts: int = 1
    structured_attempts: int = 2
    reliability_attempts: int = 3
    structured_retry_on_errors: bool = False   # structured повторяет и при ошибках провайдера (а не только repair)
    repair_full_context: bool = False          # repair отправляет весь контекст заново, а не только ошибку
    retry_backoff_s: float = 0.4               # backoff reliability: 0.4, 0.8, 1.6 ...
    fallback_route: str = ROUTE_LOCAL          # запасная модель reliability после исчерпания попыток
    # таймауты (курс 9)
    api_deadline_s: float = 30.0
    agent_step_timeout_s: float = 20.0
    llm_timeout_s: float = 12.0
    cancel_on_deadline: bool = True            # дедлайн пробрасывается вниз и отменяет генерацию
    job_deadline_s: float = 1800.0             # дедлайн задач job API (agent, batch)
    # degraded mode (курс 9)
    degraded_mode: bool = True                 # при недоступности retrieval отвечать без него
    degraded_route: str = ROUTE_LOCAL          # куда идёт запрос в degraded mode
    # агенты (курс 7)
    agent_max_steps: int = 40
    agent_budget_rub: Optional[float] = 150.0  # None = без бюджета в реальном времени
    agent_loop_guard: str = GUARD_PROGRESS
    agent_progress_window: int = 5             # шагов без прогресса до срабатывания GUARD_PROGRESS
    # HITL (курс 8)
    hitl_threshold: float = 0.47               # confidence ниже -> ручная проверка
    hitl_auto_approve_s: Optional[float] = None  # auto-approve, если проверка ждёт дольше (None = никогда)
    feature_flags: frozenset = DEFAULT_FLAGS

    def __post_init__(self) -> None:
        object.__setattr__(self, "source_weights", _freeze_weights(self.source_weights))
        object.__setattr__(self, "feature_flags", frozenset(self.feature_flags))
        problems = []
        if not 0.0 <= self.routing_threshold <= 1.0:
            problems.append("routing_threshold in [0, 1]")
        if self.large_model not in MODELS:
            problems.append("large_model unknown")
        if self.context_budget_tokens < 0:
            problems.append("context_budget_tokens >= 0")
        if not 0.0 <= self.compression <= 0.9:
            problems.append("compression in [0, 0.9]")
        if self.reranker not in (RERANKER_FULL, RERANKER_LITE):
            problems.append("reranker full/lite")
        if self.cache_ttl_s < 0:
            problems.append("cache_ttl_s >= 0")
        if self.prompt_layout not in (LAYOUT_STATIC_FIRST, LAYOUT_DYNAMIC_FIRST):
            problems.append("prompt_layout")
        for name in ("routing_attempts", "structured_attempts", "reliability_attempts", "agent_max_steps",
                     "agent_progress_window"):
            if getattr(self, name) < 1:
                problems.append(f"{name} >= 1")
        if self.fallback_route not in (ROUTE_LOCAL, ROUTE_CLOUD, ROUTE_NONE):
            problems.append("fallback_route")
        if self.degraded_route not in (ROUTE_LOCAL, ROUTE_CLOUD):
            problems.append("degraded_route")
        for name in ("api_deadline_s", "agent_step_timeout_s", "llm_timeout_s", "job_deadline_s"):
            if getattr(self, name) <= 0:
                problems.append(f"{name} > 0")
        if self.retry_backoff_s < 0:
            problems.append("retry_backoff_s >= 0")
        if self.agent_loop_guard not in (GUARD_IDENTICAL, GUARD_PROGRESS):
            problems.append("agent_loop_guard")
        if self.agent_budget_rub is not None and self.agent_budget_rub <= 0:
            problems.append("agent_budget_rub > 0 or None")
        if not 0.0 <= self.hitl_threshold <= 1.0:
            problems.append("hitl_threshold in [0, 1]")
        if problems:
            raise ValueError("invalid SystemConfig: " + "; ".join(problems))

    # --- удобства -------------------------------------------------------------------------
    @property
    def weights(self) -> dict[str, float]:
        """Веса источников как dict (по умолчанию 1.0 для отсутствующих)."""
        out = {s: 1.0 for s in SOURCES}
        out.update(dict(self.source_weights))
        return out

    def with_(self, **changes: Any) -> "SystemConfig":
        """Новая конфигурация с изменениями (валидируется). Неизвестное поле -> TypeError."""
        return replace(self, **changes)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if f.name == "source_weights":
                value = dict(value)
            elif f.name == "feature_flags":
                value = sorted(value)
            out[f.name] = value
        return out

    @property
    def version(self) -> str:
        """Короткий хэш содержимого (без name): одинаковые ручки -> одинаковая версия."""
        data = self.to_dict()
        data.pop("name")
        raw = json.dumps(data, sort_keys=True, default=str, ensure_ascii=True)
        return "cfg-" + hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10]

    def diff(self, other: "SystemConfig") -> dict[str, tuple[Any, Any]]:
        """{поле: (значение в self, значение в other)} для отличающихся полей (name не сравнивается)."""
        a, b = self.to_dict(), other.to_dict()
        return {k: (a[k], b[k]) for k in a if k != "name" and a[k] != b[k]}


def production_ready() -> SystemConfig:
    """Исправленная конфигурация: один владелец retry (reliability), согласованная иерархия таймаутов
    с отменой по дедлайну, проверка политики данных, degraded mode на своих GPU, loop guard по прогрессу
    и бюджету, без auto-approve."""
    return SystemConfig(name="production-ready")


def baseline() -> SystemConfig:
    """Базовая конфигурация уроков оптимизации и экономики (= production_ready())."""
    return replace(production_ready(), name="baseline")


def staging_as_found() -> SystemConfig:
    """Staging «как нашли» (уроки 1.1, 1.3, 2.1, 3.1, 4.3, 7.1): каждая ручка выставлена своей командой.

    - retry в routing, structured и reliability по 3 попытки, structured повторяет и при ошибках
      провайдера -> 3 x 3 x 3 = 27 вызовов на один запрос при отказе провайдера; fallback нет;
    - таймауты api 30 с < agent step 45 с < llm 60 с, дедлайн не пробрасывается (генерация после 504);
    - routing не учитывает возможности моделей по JSON-схеме, repair шлёт полный контекст;
    - context engine режет контекст своим бюджетом 2200 токенов;
    - вес Slack оставлен из эксперимента (1.0 при Confluence 1.0);
    - degraded mode уходит в облако, единой проверки политики данных нет;
    - агент: loop guard по идентичным вызовам, 500 шагов, без бюджета, дедлайн задачи 4 часа;
    - HITL auto-approve через 4 часа.
    """
    return SystemConfig(
        name="staging-as-found",
        schema_aware_routing=False,
        data_policy_check=False,
        context_budget_tokens=2200,
        source_weights={**dict(_DEFAULT_WEIGHTS), SOURCE_SLACK: 1.0},
        cache_ttl_s=3600.0,
        routing_attempts=3,
        structured_attempts=3,
        reliability_attempts=3,
        structured_retry_on_errors=True,
        repair_full_context=True,
        fallback_route=ROUTE_NONE,
        api_deadline_s=30.0,
        agent_step_timeout_s=45.0,
        llm_timeout_s=60.0,
        cancel_on_deadline=False,
        job_deadline_s=4 * 3600.0,
        degraded_route=ROUTE_CLOUD,
        agent_max_steps=500,
        agent_budget_rub=None,
        agent_loop_guard=GUARD_IDENTICAL,
        hitl_auto_approve_s=4 * 3600.0,
    )


# ============================================================================== Outcome


@dataclass(frozen=True)
class Outcome:
    """Результат обработки одного запроса. Словари — только для чтения (не изменяйте их)."""

    request_id: str
    tenant: str
    request_class: str
    topic: str
    status: str                      # STATUSES
    error_kind: Optional[str]        # ERR_* или None
    correct: Optional[bool]          # правильный ли ответ (у не-ok статусов — False)
    p_correct: float                 # вероятность правильного ответа на реализованном пути (0 у не-ok)
    confidence: float                # самооценка системы (то, что видит HITL)
    model: Optional[str]             # модель, давшая (последний) ответ
    route: Optional[str]             # ROUTE_LOCAL / ROUTE_CLOUD
    degraded: bool                   # ответ в degraded mode (без retrieval или на запасной модели)
    escalated: bool                  # каскад: ответ малой модели перегенерирован большой
    llm_calls: int                   # все вызовы LLM, включая неудачные, repair и fallback
    attempts: dict                   # {LAYER_*: число повторов, инициированных слоем}
    latency_s: float                 # что увидел пользователь (для interactive не больше api_deadline_s)
    ttft_s: Optional[float]          # время до первого токена финального ответа (от прихода запроса)
    stage_latency: dict              # {STAGE_*: секунды работы бэкенда на этапе}
    tokens_in: int
    tokens_out: int
    wasted_tokens: int               # токены, обработанные после истечения дедлайна (ответ уже никому не нужен)
    cost: dict                       # {COST_*: ₽}
    cost_rub: float                  # сумма cost
    cache_hit: bool                  # ответ из кэша ответов
    prefix_cache_hit: bool           # первый вызов LLM попал в prefix cache
    needs_review: bool               # ответ отправлен на ручную проверку
    auto_approved: bool              # проверка не состоялась: ответ одобрен по таймеру
    review_wait_s: float
    data_policy_violation: bool      # данные local_only-запроса ушли в облачную модель
    agent_steps: int
    agent_stop: Optional[str]        # done / max_steps / budget / loop_guard / timeout / None
    top_source: Optional[str]
    versions: dict                   # {"config", "index", "embedding", "prompt", "model"}
    active_faults: tuple             # kind-ы активных отказов
    trace: Optional[Trace]

    @property
    def ok(self) -> bool:
        return self.status == STATUS_OK_

    @property
    def interactive(self) -> bool:
        return self.request_class in INTERACTIVE_CLASSES


# ============================================================================ модель качества

_CONTEXT_NEED = {REQ_RAG: 3000, REQ_MULTI_HOP: 6500, REQ_BATCH: 5000, REQ_AGENT: 4000}
_CONTEXT_SENS = {REQ_RAG: 0.25, REQ_MULTI_HOP: 0.40, REQ_BATCH: 0.20, REQ_AGENT: 0.20}
_COMPRESSION_SENS = {REQ_RAG: 0.08, REQ_MULTI_HOP: 0.15, REQ_BATCH: 0.08, REQ_AGENT: 0.08}
# «малая модель x сильное сжатие» на multi_hop: до 25% сжатия малая модель справляется, дальше штраф
# K * (compression - 0.25)^2 сверх обычного штрафа за сжатие (при 0.45 это 0.32)
_SMALL_COMPRESSION_INTERACTION = 8.0
_SMALL_COMPRESSION_FROM = 0.25
_NO_RETRIEVAL_PENALTY = {REQ_RAG: 0.40, REQ_MULTI_HOP: 0.50, REQ_BATCH: 0.35, REQ_AGENT: 0.30}
# lite-реранкер теряет нужный фрагмент чаще всего на регуляторных вопросах (длинные похожие нормы)
_RERANK_LITE_PENALTY = {SLICE_REGULATORY: 0.13, SLICE_CONTRACTS: 0.0, SLICE_PRODUCTS: 0.0,
                        SLICE_INTERNAL_POLICY: 0.0, SLICE_PROCEDURES: 0.0}
# устаревшее сообщение из Slack перевешивает Confluence
_SLACK_PENALTY = {SLICE_REGULATORY: 0.18, SLICE_CONTRACTS: 0.08, SLICE_PRODUCTS: 0.10,
                  SLICE_INTERNAL_POLICY: 0.25, SLICE_PROCEDURES: 0.22}
_STALE_INDEX_PENALTY = {SLICE_REGULATORY: 0.35, SLICE_CONTRACTS: 0.20, SLICE_PRODUCTS: 0.15,
                        SLICE_INTERNAL_POLICY: 0.10, SLICE_PROCEDURES: 0.10}
_EMBEDDING_MISMATCH_PENALTY = 0.40
_PROMPT_REGRESSION_PENALTY = 0.12
_SCHEMA_MISMATCH_MALFORMED = 0.35   # малая модель без поддержки строгой схемы на agent/batch
# множитель доли битого JSON по классу: чем сложнее схема ответа, тем чаще ошибки
_MALFORMED_CLASS = {REQ_SIMPLE: 0.5, REQ_RAG: 1.0, REQ_MULTI_HOP: 1.5, REQ_AGENT: 1.0, REQ_BATCH: 2.0}
# каскад: доля ответов малой модели, отправляемых на перегенерацию большой = k * (1 - качество малой)
_ESCALATION_FACTOR = 2.0
# средний интервал обновления документов среза (секунды): чем чаще, тем быстрее «протухает» кэш
_DOC_UPDATE_INTERVAL_S = {SLICE_REGULATORY: 8 * 3600.0, SLICE_CONTRACTS: 6 * 3600.0,
                          SLICE_PRODUCTS: 24 * 3600.0, SLICE_INTERNAL_POLICY: 48 * 3600.0,
                          SLICE_PROCEDURES: 48 * 3600.0}
_CACHE_MAX_HIT = {REQ_SIMPLE: 0.45, REQ_RAG: 0.25, REQ_MULTI_HOP: 0.30}
_CACHE_TAU_S = 4 * 3600.0
_STALE_ANSWER_P = 0.10
_P_MIN, _P_MAX = 0.02, 0.99


def _slack_dominance(weights: Mapping[str, float], drift: float) -> float:
    """0..1: насколько Slack перевешивает основной источник (0 — Slack не мешает)."""
    slack = weights[SOURCE_SLACK] * (1.0 + 3.0 * drift)
    main = max(weights[SOURCE_CONFLUENCE], 1e-9)
    return min(1.0, max(0.0, (slack / main - 0.4) / 0.6))


def _quality(cfg: SystemConfig, model: str, req: SimRequest, faults: Mapping[str, float],
             retrieval_ok: bool, slack_dom: float) -> float:
    """Вероятность правильного ответа: базовое качество модели минус объяснимые штрафы слоёв."""
    cls = req.request_class
    p = MODELS[model].quality_for(cls)
    if cls in _CONTEXT_NEED:  # классы, которым нужен контекст из retrieval
        if not retrieval_ok:
            p -= _NO_RETRIEVAL_PENALTY[cls]
        else:
            coverage = min(1.0, cfg.context_budget_tokens / _CONTEXT_NEED[cls])
            p -= _CONTEXT_SENS[cls] * (1.0 - coverage)
            c2 = cfg.compression ** 2
            p -= _COMPRESSION_SENS[cls] * c2
            if model == MODEL_LOCAL_SMALL and cls == REQ_MULTI_HOP:
                p -= _SMALL_COMPRESSION_INTERACTION * max(0.0, cfg.compression - _SMALL_COMPRESSION_FROM) ** 2
            if cfg.reranker == RERANKER_LITE or FLAG_RERANK not in cfg.feature_flags:
                p -= _RERANK_LITE_PENALTY[req.topic]
            p -= _SLACK_PENALTY[req.topic] * slack_dom
            mismatch = faults.get(FAULT_EMBEDDING_MISMATCH, 0.0)
            if cfg.embedding_model_index != cfg.embedding_model_query:
                mismatch = 1.0
            p -= _EMBEDDING_MISMATCH_PENALTY * mismatch
            p -= _STALE_INDEX_PENALTY[req.topic] * faults.get(FAULT_INDEX_STALE, 0.0)
    p -= _PROMPT_REGRESSION_PENALTY * faults.get(FAULT_PROMPT_REGRESSION, 0.0)
    return min(_P_MAX, max(_P_MIN, p))


# ================================================================== задержка и вспомогательное

_API_OVERHEAD_S = 0.015
_CACHE_LOOKUP_S = 0.004
_ROUTING_S = 0.02
_EMBED_S = 0.03
_SEARCH_S = 0.05
_RERANK_S = {RERANKER_FULL: 0.20, RERANKER_LITE: 0.02}
_CONTEXT_BASE_S = 0.01
_STRUCTURED_S = 0.008
_HITL_ENQUEUE_S = 0.004
_CACHE_HIT_S = 0.01
_ERROR_LATENCY_S = {ROUTE_CLOUD: 0.3, ROUTE_LOCAL: 0.5}
_SLOW_PROVIDER_EXTRA_S = 55.0
_RETRIEVAL_DOWN_S = 0.25
_STATIC_PREFIX_TOKENS = 2400       # системный промпт + схема + few-shot: общий префикс
_DYNAMIC_HEADER_TOKENS = 60        # дата, тенант, пользователь
_PREFIX_HIT_P = {LAYOUT_STATIC_FIRST: 0.72, LAYOUT_DYNAMIC_FIRST: 0.03}
_OUT_TOKENS = {REQ_SIMPLE: (30, 70), REQ_RAG: (60, 120), REQ_MULTI_HOP: (90, 150),
               REQ_AGENT: (80, 160), REQ_BATCH: (300, 600)}
# Ожидание в очереди локального inference: экспонента со средним QUEUE_BASE * rho/(1-rho),
# rho = RHO_REF * (работа GPU на запрос относительно static_first) * load_factor.
_RHO_REF = 0.73
_QUEUE_BASE_S = 0.08
_REVIEW_WAIT_BASE_S = 600.0
_REVIEW_BACKLOG_EXTRA_S = 6 * 3600.0
_AGENT_TOOL_S = (0.2, 0.6)
_AGENT_IN_BASE = 2500
_AGENT_IN_PER_STEP = 400
_AGENT_IN_CAP = 16000
_PAGINATION_PAGES = 800            # 40 тыс. задач Jira / 50 на страницу


def _prefix_hit_rate(cfg: SystemConfig) -> float:
    return _PREFIX_HIT_P[cfg.prompt_layout]


def _gpu_load_factor(cfg: SystemConfig) -> float:
    """Во сколько раз работа GPU на типичный запрос больше, чем при static_first (для модели очереди)."""
    large = MODELS[MODEL_LOCAL_LARGE]
    total = _STATIC_PREFIX_TOKENS + _DYNAMIC_HEADER_TOKENS + 2400 + 130

    def work(hit_rate: float) -> float:
        return (total - hit_rate * _STATIC_PREFIX_TOKENS) / large.gpu_prefill_tps + 90 / large.gpu_decode_tps

    return work(_prefix_hit_rate(cfg)) / work(_PREFIX_HIT_P[LAYOUT_STATIC_FIRST])


def _request_key(seed: int, request_id: str) -> int:
    digest = hashlib.sha256(f"{seed}|{request_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


# Слоты равномерных чисел запроса (всегда вытягиваются в одном порядке — «общие случайные числа»).
(_U_COMPLEXITY, _U_CACHE, _U_CACHE_AGE, _U_PREFIX, _U_CORRECT, _U_CONF, _U_VDB, _U_SOURCE,
 _U_OUT, _U_STEPS, _U_REVIEW, _U_STALE, _U_ESC) = range(13)
_N_SLOTS = 13

_COMPLEXITY_RANGE = {REQ_SIMPLE: (0.0, 0.5), REQ_RAG: (0.15, 0.75), REQ_MULTI_HOP: (0.45, 1.0),
                     REQ_AGENT: (0.5, 1.0), REQ_BATCH: (0.3, 0.8)}


def percentile(values: Sequence[float], q: float) -> float:
    """Перцентиль q (0..100) с линейной интерполяцией (как numpy по умолчанию). Пусто -> 0.0."""
    if not values:
        return 0.0
    xs = sorted(values)
    rank = q * (len(xs) - 1) / 100.0
    lo, hi = math.floor(rank), math.ceil(rank)
    if lo == hi:
        return xs[lo]
    return xs[lo] + (xs[hi] - xs[lo]) * (rank - lo)


# ======================================================================== рабочее состояние


@dataclass
class _Call:
    ok: bool
    error_kind: Optional[str]
    malformed: bool
    model: str
    end: float
    tokens_in: int
    tokens_out: int
    ttft_at: Optional[float]


class _Work:
    """Изменяемое состояние обработки одного запроса (внутреннее)."""

    def __init__(self, system: "SimSystem", req: SimRequest, t0: float, faults: dict[str, float]):
        self.sys = system
        self.cfg = system.config
        self.req = req
        self.t0 = t0
        self.t = t0
        self.faults = faults
        key = _request_key(system.seed, req.request_id)
        rng = random.Random(key)
        self.u = [rng.random() for _ in range(_N_SLOTS)]
        self.rng = random.Random(key ^ 0x5DEECE66D)     # пошаговые вытягивания (вызовы, шаги агента)
        self.record = system.record_traces
        self.spans: list[Span] = []
        self.trace_id = f"trace-{req.request_id}"
        self.root_id = f"{req.request_id}-s0"
        self._n_spans = 0
        self.stage: dict[str, float] = {}
        self.cost = {c: 0.0 for c in COST_COMPONENTS}
        self.attempts = {layer: 0 for layer in RETRY_LAYERS}
        self.llm_calls = 0
        self.tokens_in = 0
        self.tokens_out = 0
        self.wasted = 0
        self.violation = False
        self.degraded = False
        self.escalated = False
        self.policy_blocked = False
        self.prefix_hit: Optional[bool] = None
        self.gpu_busy_rub = 0.0
        if req.interactive:
            self.deadline = t0 + self.cfg.api_deadline_s
        else:
            self.deadline = t0 + self.cfg.job_deadline_s
        self.cancel = self.cfg.cancel_on_deadline

    # --- трейс ---------------------------------------------------------------------------
    def span(self, name: str, stage: str, start: float, end: float, *, parent: Optional[str] = None,
             kind: str = KIND_OTHER, attrs: Optional[dict] = None, error: Optional[str] = None) -> str:
        self.stage[stage] = self.stage.get(stage, 0.0) + max(0.0, end - start)
        if not self.record:
            return ""
        self._n_spans += 1
        span_id = f"{self.req.request_id}-s{self._n_spans}"
        a = {ATTR_SPAN_KIND: kind, ATTR_STAGE: stage}
        if attrs:
            a.update({k: v for k, v in attrs.items() if v is not None})
        if error:
            a[ATTR_ERROR_KIND] = error
        self.spans.append(Span(name=name, trace_id=self.trace_id, span_id=span_id,
                               parent_id=parent or self.root_id, start_time=start, end_time=max(end, start),
                               status=STATUS_ERROR if error else STATUS_OK, error=error, attributes=a))
        return span_id

    def stage_only(self, stage: str, seconds: float) -> None:
        self.stage[stage] = self.stage.get(stage, 0.0) + seconds

    # --- деньги -------------------------------------------------------------------------
    def charge(self, component: str, rub: float) -> None:
        self.cost[component] += rub

    # --- один вызов LLM -------------------------------------------------------------------
    def llm_call(self, model_name: str, tokens_in: int, tokens_out: int, *, purpose: str,
                 layer: Optional[str], limit_s: float, parent: Optional[str] = None,
                 extra_malformed: float = 0.0, step: Optional[int] = None) -> _Call:
        """Вызов модели начиная с self.t. Учитывает отказы, очередь, prefix cache, таймаут и дедлайн."""
        cfg, model = self.cfg, MODELS[model_name]
        self.llm_calls += 1
        attempt_no = self.llm_calls
        start = self.t
        if model.route == ROUTE_CLOUD and self.req.local_only:
            self.violation = True
        if self.cancel:
            limit_s = min(limit_s, max(0.0, self.deadline - start))
        r = self.rng
        u_err, u_mal, u_queue, u_prefix = r.random(), r.random(), r.random(), r.random()
        # prefix cache: первый вызов — по слоту запроса (общие случайные числа), остальные — по шагу
        u_p = self.u[_U_PREFIX] if self.prefix_hit is None else u_prefix
        prefix_hit = u_p < _prefix_hit_rate(cfg)
        if self.prefix_hit is None:
            self.prefix_hit = prefix_hit
        cached = _STATIC_PREFIX_TOKENS if prefix_hit else 0
        cached = min(cached, tokens_in)
        uncached = tokens_in - cached
        # отказы
        if model.is_local:
            err_p = model.error_rate + self.faults.get(FAULT_LOCAL_GPU_OOM, 0.0)
            err_kind = ERR_LOCAL_UNAVAILABLE
        else:
            err_p = model.error_rate + self.faults.get(FAULT_PROVIDER_ERRORS, 0.0)
            err_kind = ERR_PROVIDER
        attrs = {ATTR_REQUEST_MODEL: model_name, ATTR_ROUTE: model.route, ATTR_ATTEMPT: attempt_no,
                 ATTR_LLM_PURPOSE: purpose, ATTR_RETRY_LAYER: layer, ATTR_PROMPT_VERSION: cfg.prompt_version,
                 ATTR_PREFIX_CACHE_HIT: prefix_hit, ATTR_AGENT_STEP: step}
        if u_err < min(1.0, err_p):
            dur = min(_ERROR_LATENCY_S[model.route], limit_s) if limit_s > 0 else 0.0
            end = start + dur
            self._account(model, tokens_in=0, out=0, cached=0, start=start, end=end, purpose=purpose)
            attrs.update({ATTR_INPUT_TOKENS: 0, ATTR_OUTPUT_TOKENS: 0, ATTR_LLM_OUTCOME: "error",
                          ATTR_COST_RUB: 0.0})
            self.span(f"llm.{model_name}", STAGE_LLM, start, end, parent=parent, kind=KIND_GENERATION,
                      attrs=attrs, error=err_kind)
            self.t = end
            return _Call(False, err_kind, False, model_name, end, 0, 0, None)
        # задержка: очередь (локально) + TTFT + prefill + decode (+ «зависание» провайдера)
        queue = 0.0
        if model.is_local:
            queue = -self.sys.queue_mean_s * math.log(1.0 - u_queue)
        stall = 0.0 if model.is_local else _SLOW_PROVIDER_EXTRA_S * self.faults.get(FAULT_PROVIDER_TIMEOUT, 0.0)
        prefill = model.ttft_base_s + uncached / model.prefill_tps + stall
        decode = tokens_out / model.decode_tps
        full = queue + prefill + decode
        timed_out = full > limit_s
        end = start + min(full, limit_s)
        decode_start = start + queue + prefill
        if timed_out:
            done_out = int(tokens_out * max(0.0, min(1.0, (end - decode_start) / decode))) if decode > 0 else 0
        else:
            done_out = tokens_out
        processed_in = tokens_in if end > start + queue else 0
        # деньги и токены
        self._account(model, tokens_in=processed_in, out=done_out, cached=cached if processed_in else 0,
                      start=start, end=end, purpose=purpose)
        # токены после дедлайна
        if end > self.deadline:
            if start >= self.deadline:
                self.wasted += processed_in + done_out
            elif decode > 0 and done_out:
                after = max(0.0, end - max(self.deadline, decode_start))
                self.wasted += int(min(done_out, after * model.decode_tps))
        malformed = False
        outcome = "ok"
        if timed_out:
            outcome = "timeout"
        else:
            mal_p = (model.malformed_rate * _MALFORMED_CLASS[self.req.request_class] + extra_malformed
                     + 0.4 * self.faults.get(FAULT_MALFORMED_JSON, 0.0))
            malformed = u_mal < min(1.0, mal_p)
            if malformed:
                outcome = "malformed"
        attrs.update({ATTR_INPUT_TOKENS: processed_in, ATTR_OUTPUT_TOKENS: done_out, ATTR_LLM_OUTCOME: outcome,
                      ATTR_QUEUE_WAIT_S: queue if model.is_local else None,
                      ATTR_COST_RUB: self._last_cost})
        sid = self.span(f"llm.{model_name}", STAGE_LLM, start, end, parent=parent, kind=KIND_GENERATION,
                        attrs=attrs, error=ERR_TIMEOUT if timed_out else None)
        # дочерние этапы: queue -> prefill -> decode (обрезаются по концу вызова)
        cursor = start
        for stage, length in ((STAGE_QUEUE, queue), (STAGE_PREFILL, prefill), (STAGE_DECODE, decode)):
            seg_end = min(end, cursor + length)
            if seg_end > cursor:
                self.span(stage, stage, cursor, seg_end, parent=sid or None, kind=KIND_OTHER)
                self.stage[STAGE_LLM] = self.stage.get(STAGE_LLM, 0.0) - (seg_end - cursor)
            cursor += length
        self.t = end
        ttft_at = decode_start if decode_start < end else None
        if timed_out:
            return _Call(False, ERR_TIMEOUT, False, model_name, end, processed_in, done_out, ttft_at)
        return _Call(True, None, malformed, model_name, end, processed_in, done_out, ttft_at)

    _last_cost = 0.0

    def _account(self, model: ModelSpec, *, tokens_in: int, out: int, cached: int, start: float, end: float,
                 purpose: str) -> None:
        self.tokens_in += tokens_in
        self.tokens_out += out
        if model.is_local:
            busy_s = (tokens_in - cached) / model.gpu_prefill_tps + out / model.gpu_decode_tps
            busy_rub = busy_s * model.gpu_rub_per_hour / 3600.0
            idle_rub = busy_rub * (1.0 - GPU_TARGET_UTILIZATION) / GPU_TARGET_UTILIZATION
            rub = busy_rub
            self.charge(COST_GPU, idle_rub)
        else:
            billed_in = (tokens_in - cached) + cached * CLOUD_CACHED_INPUT_DISCOUNT
            rub = billed_in / 1000.0 * model.rub_per_1k_in + out / 1000.0 * model.rub_per_1k_out
        component = COST_LLM if purpose in (PURPOSE_ANSWER, PURPOSE_AGENT_STEP) else COST_RETRIES_REPAIR
        self.charge(component, rub)
        self._last_cost = rub


# ============================================================================== система


class SimSystem:
    """Детерминированная модель всей системы.

    SimSystem(config, faults=(), seed=0, record_traces=True, load_factor=1.0)
      - handle(request, now_s=None) -> Outcome: now_s — момент обработки (по умолчанию request.arrival_s);
        отказы берутся активные в этот момент для тенанта запроса;
      - run(requests) -> list[Outcome];
      - evaluate(cases) -> RunSummary (accuracy, по срезам/классам/тенантам, p50/p95, стоимость, ошибки);
      - load_factor масштабирует загрузку локального GPU-флота (очередь растёт как rho/(1-rho)).
    """

    def __init__(self, config: SystemConfig, *, faults: Iterable[Fault] = (), seed: int = 0,
                 record_traces: bool = True, load_factor: float = 1.0) -> None:
        if load_factor <= 0:
            raise ValueError("load_factor must be > 0")
        self.config = config
        self.faults = tuple(faults)
        self.seed = seed
        self.record_traces = record_traces
        self.load_factor = load_factor
        # производные величины конфигурации считаются один раз
        self.config_version = config.version
        self._weights = config.weights
        rho = min(0.95, _RHO_REF * _gpu_load_factor(config) * load_factor)
        self.gpu_rho = rho
        self.queue_mean_s = _QUEUE_BASE_S * rho / (1.0 - rho)

    # --- публичное API -------------------------------------------------------------------
    def with_config(self, config: SystemConfig) -> "SimSystem":
        return SimSystem(config, faults=self.faults, seed=self.seed, record_traces=self.record_traces,
                         load_factor=self.load_factor)

    def with_faults(self, faults: Iterable[Fault]) -> "SimSystem":
        return SimSystem(self.config, faults=faults, seed=self.seed, record_traces=self.record_traces,
                         load_factor=self.load_factor)

    def active_faults(self, t_s: float, tenant: Optional[str] = None) -> dict[str, float]:
        """{kind: максимальная интенсивность} активных в момент t_s отказов для тенанта."""
        out: dict[str, float] = {}
        for f in self.faults:
            if f.active(t_s, tenant):
                out[f.kind] = max(out.get(f.kind, 0.0), f.intensity)
        return out

    def run(self, requests: Iterable[SimRequest]) -> list[Outcome]:
        return [self.handle(r) for r in requests]

    def evaluate(self, cases: Iterable[EvalCase | SimRequest]) -> "RunSummary":
        reqs = [c.request if isinstance(c, EvalCase) else c for c in cases]
        return summarize(self.run(reqs))

    # --- один запрос ---------------------------------------------------------------------
    def handle(self, request: SimRequest, now_s: Optional[float] = None) -> Outcome:
        t0 = request.arrival_s if now_s is None else float(now_s)
        faults = self.active_faults(t0, request.tenant)
        w = _Work(self, request, t0, faults)
        cfg = self.config
        req = request
        w.t += _API_OVERHEAD_S
        w.stage_only(STAGE_API, _API_OVERHEAD_S)

        if req.request_class == REQ_AGENT:
            if FLAG_AGENTS not in cfg.feature_flags:
                return self._finish(w, status=STATUS_REJECTED, error=ERR_AGENTS_DISABLED, model=None, p=0.0,
                                    retrieval_ok=True, slack_dom=0.0, top_source=None, cache_hit=False,
                                    ttft_at=None, end=w.t, agent_steps=0, agent_stop=None)
            return self._handle_agent(w)

        # complexity и решение routing (span routing пишется только при промахе кэша)
        complexity = self._complexity(w)
        model = self._route(req, complexity)
        slack_dom = _slack_dominance(self._weights, faults.get(FAULT_SOURCE_WEIGHT_DRIFT, 0.0))
        top_source = self._top_source(w, slack_dom) if req.request_class in RETRIEVAL_CLASSES else None

        # кэш ответов
        if (FLAG_RESPONSE_CACHE in cfg.feature_flags and req.request_class in CACHEABLE_CLASSES
                and cfg.cache_ttl_s > 0):
            hit_p = _CACHE_MAX_HIT[req.request_class] * (1.0 - math.exp(-cfg.cache_ttl_s / _CACHE_TAU_S))
            hit = w.u[_U_CACHE] < hit_p
            start = w.t
            w.t += _CACHE_LOOKUP_S + (_CACHE_HIT_S if hit else 0.0)
            w.span("cache.lookup", STAGE_CACHE, start, w.t, attrs={ATTR_CACHE_HIT: hit})
            if hit:
                age = w.u[_U_CACHE_AGE] * cfg.cache_ttl_s
                stale_p = 1.0 - math.exp(-age / _DOC_UPDATE_INTERVAL_S[req.topic])
                fresh = _quality(cfg, model, req, faults, True, slack_dom)
                # устаревший ответ: система об этом не знает, её confidence считается по свежему качеству
                p = _STALE_ANSWER_P if w.u[_U_STALE] < stale_p else fresh
                return self._finish(w, status=STATUS_OK_, error=None, model=model, p=p, retrieval_ok=True,
                                    slack_dom=slack_dom, top_source=top_source, cache_hit=True, ttft_at=w.t,
                                    end=w.t, agent_steps=0, agent_stop=None, p_belief=fresh)

        start = w.t
        w.t += _ROUTING_S
        w.span("routing", STAGE_ROUTING, start, w.t, kind=KIND_ROUTING,
               attrs={ATTR_ROUTING_COMPLEXITY: round(complexity, 4), ATTR_ROUTING_DECISION: model,
                      ATTR_ROUTE: MODELS[model].route})

        # retrieval -> rerank -> context
        retrieval_ok = True
        context_tokens = 0
        if req.request_class in RETRIEVAL_CLASSES:
            hops = 2 if req.request_class == REQ_MULTI_HOP else 1
            start = w.t
            if w.u[_U_VDB] < faults.get(FAULT_VECTOR_DB_DOWN, 0.0):
                w.t += _RETRIEVAL_DOWN_S
                w.span("retrieval", STAGE_RETRIEVAL, start, w.t, kind=KIND_RETRIEVAL,
                       attrs={ATTR_INDEX_VERSION: cfg.index_version}, error=ERR_RETRIEVAL_DOWN)
                if not cfg.degraded_mode:
                    return self._finish(w, status=STATUS_ERROR_, error=ERR_RETRIEVAL_DOWN, model=None, p=0.0,
                                        retrieval_ok=False, slack_dom=slack_dom, top_source=None,
                                        cache_hit=False, ttft_at=None, end=w.t, agent_steps=0, agent_stop=None)
                retrieval_ok = False
                w.degraded = True
                top_source = None
                model = self._degraded_model(req, complexity)
            else:
                w.t += hops * (_EMBED_S + _SEARCH_S)
                w.charge(COST_EMBEDDINGS, hops * EMBED_RUB_PER_HOP)
                sources = _SLICE_SOURCES[req.topic]
                w.span("retrieval", STAGE_RETRIEVAL, start, w.t, kind=KIND_RETRIEVAL,
                       attrs={ATTR_INDEX_VERSION: cfg.index_version, ATTR_EMBEDDING_MODEL: cfg.embedding_model_index,
                              ATTR_SOURCES: ",".join(sources), ATTR_TOP_SOURCE: top_source,
                              ATTR_COST_RUB: round(hops * EMBED_RUB_PER_HOP, 6)})
                if FLAG_RERANK in cfg.feature_flags:
                    start = w.t
                    w.t += _RERANK_S[cfg.reranker]
                    w.charge(COST_RERANK, RERANK_RUB[cfg.reranker])
                    w.span("rerank", STAGE_RERANK, start, w.t, kind=KIND_RETRIEVAL,
                           attrs={ATTR_RERANKER: cfg.reranker, ATTR_COST_RUB: RERANK_RUB[cfg.reranker]})
                need = _CONTEXT_NEED[req.request_class]
                context_tokens = int(min(cfg.context_budget_tokens, need) * (1.0 - cfg.compression))
                start = w.t
                w.t += _CONTEXT_BASE_S + context_tokens * 2e-6
                w.span("context", STAGE_CONTEXT, start, w.t, attrs={ATTR_CONTEXT_TOKENS: context_tokens})

        # генерация: routing -> structured -> reliability
        tokens_in = _STATIC_PREFIX_TOKENS + _DYNAMIC_HEADER_TOKENS + context_tokens + req.prompt_tokens
        lo, hi = _OUT_TOKENS[req.request_class]
        tokens_out = int(lo + (hi - lo) * w.u[_U_OUT])
        extra_mal = 0.0
        if (not cfg.schema_aware_routing and model == MODEL_LOCAL_SMALL
                and req.request_class in STRICT_SCHEMA_CLASSES):
            extra_mal = _SCHEMA_MISMATCH_MALFORMED
        call, final_model = self._generate(w, model, tokens_in, tokens_out, extra_mal)
        if call is None or not call.ok:
            error = call.error_kind if call is not None else ERR_TIMEOUT
            status = STATUS_ERROR_
            if w.policy_blocked:   # безопасный отказ вместо вызова облака для local_only
                status, error = STATUS_REJECTED, ERR_POLICY_BLOCKED
            return self._finish(w, status=status, error=error, model=final_model, p=0.0,
                                retrieval_ok=retrieval_ok, slack_dom=slack_dom, top_source=top_source,
                                cache_hit=False, ttft_at=None, end=w.t, agent_steps=0, agent_stop=None)
        if call.malformed:
            return self._finish(w, status=STATUS_ERROR_, error=ERR_MALFORMED_JSON, model=final_model, p=0.0,
                                retrieval_ok=retrieval_ok, slack_dom=slack_dom, top_source=top_source,
                                cache_hit=False, ttft_at=call.ttft_at, end=w.t, agent_steps=0, agent_stop=None)
        # каскад: часть ответов малой модели перегенерируется большой (скрытая стоимость — retries_repair)
        if cfg.escalation and final_model == MODEL_LOCAL_SMALL:
            esc_p = _ESCALATION_FACTOR * (1.0 - MODELS[MODEL_LOCAL_SMALL].quality_for(req.request_class))
            if w.u[_U_ESC] < esc_p and not self._deadline_passed(w):
                w.escalated = True
                large = self._large_for(req)
                esc_call, esc_model = self._reliability(w, large, tokens_in, tokens_out, purpose=PURPOSE_ESCALATION,
                                                        layer=None, extra_mal=0.0)
                self._structured_span(w, esc_call)
                if esc_call is not None and esc_call.ok and not esc_call.malformed:
                    call, final_model = esc_call, esc_model
        p = _quality(cfg, final_model, req, faults, retrieval_ok, slack_dom)
        return self._finish(w, status=STATUS_OK_, error=None, model=final_model, p=p, retrieval_ok=retrieval_ok,
                            slack_dom=slack_dom, top_source=top_source, cache_hit=False, ttft_at=call.ttft_at,
                            end=w.t, agent_steps=0, agent_stop=None)

    # --- routing ------------------------------------------------------------------------
    def _complexity(self, w: _Work) -> float:
        if w.req.complexity is not None:
            return w.req.complexity
        lo, hi = _COMPLEXITY_RANGE[w.req.request_class]
        return lo + (hi - lo) * w.u[_U_COMPLEXITY]

    def _large_for(self, req: SimRequest) -> str:
        if req.local_only or MODELS[self.config.large_model].is_local:
            return MODEL_LOCAL_LARGE
        return self.config.large_model

    def _route(self, req: SimRequest, complexity: float) -> str:
        """Routing всегда знает тенанта и класс данных: local_only не уходит в облако на основном пути."""
        cfg = self.config
        if complexity < cfg.routing_threshold:
            if cfg.schema_aware_routing and req.request_class in STRICT_SCHEMA_CLASSES:
                return self._large_for(req)
            return MODEL_LOCAL_SMALL
        return self._large_for(req)

    def _degraded_model(self, req: SimRequest, complexity: float) -> str:
        """Модель для ответа без retrieval. degraded_route=cloud уводит в облако и local_only-запросы,
        если нет единой проверки политики данных (дефект staging, урок 3.1)."""
        cfg = self.config
        if cfg.degraded_route == ROUTE_CLOUD:
            if req.local_only and cfg.data_policy_check:
                return MODEL_LOCAL_LARGE
            return MODEL_CLOUD_LARGE
        return MODEL_LOCAL_SMALL if complexity < cfg.routing_threshold else MODEL_LOCAL_LARGE

    def _fallback_model(self, failed: str) -> Optional[str]:
        """Запасная модель reliability-слоя (без учёта политики данных); None — запасной нет."""
        cfg = self.config
        if cfg.fallback_route == ROUTE_NONE:
            return None
        if cfg.fallback_route == ROUTE_CLOUD:
            return MODEL_LOCAL_LARGE if MODELS[failed].route == ROUTE_CLOUD else MODEL_CLOUD_LARGE
        # fallback на свои GPU
        return None if MODELS[failed].is_local else MODEL_LOCAL_LARGE

    def _top_source(self, w: _Work, slack_dom: float) -> str:
        if w.u[_U_SOURCE] < 0.85 * slack_dom:
            return SOURCE_SLACK
        return _SLICE_SOURCES[w.req.topic][0]

    # --- генерация с тремя слоями повторов ----------------------------------------------
    def _call_limit(self, w: _Work) -> float:
        cfg = self.config
        if w.req.request_class == REQ_AGENT:
            return min(cfg.llm_timeout_s, cfg.agent_step_timeout_s)
        return cfg.llm_timeout_s

    def _deadline_passed(self, w: _Work) -> bool:
        return w.cancel and w.t >= w.deadline

    def _reliability(self, w: _Work, model: str, tokens_in: int, tokens_out: int, *, purpose: str,
                     layer: Optional[str], extra_mal: float, parent: Optional[str] = None,
                     step: Optional[int] = None) -> tuple[Optional[_Call], str]:
        """Reliability-слой: до reliability_attempts попыток с backoff, затем fallback-модель."""
        cfg = self.config
        limit = self._call_limit(w)
        call: Optional[_Call] = None
        for k in range(cfg.reliability_attempts):
            if k > 0:
                if self._deadline_passed(w):
                    break
                # таймаут не повторяется на той же модели (она «висит»): сразу к fallback
                if call is not None and call.error_kind == ERR_TIMEOUT:
                    break
                w.attempts[LAYER_RELIABILITY] += 1
                backoff = cfg.retry_backoff_s * (2 ** (k - 1))
                if w.cancel:
                    backoff = min(backoff, max(0.0, w.deadline - w.t))
                w.t += backoff
                w.stage_only(STAGE_BACKOFF, backoff)
                purpose_k, layer_k = PURPOSE_RETRY, LAYER_RELIABILITY
            else:
                purpose_k, layer_k = purpose, layer
            if self._deadline_passed(w):
                break
            call = w.llm_call(model, tokens_in, tokens_out, purpose=purpose_k, layer=layer_k, limit_s=limit,
                              parent=parent, extra_malformed=extra_mal, step=step)
            if call.ok:
                return call, model
        if call is not None and not call.ok and not self._deadline_passed(w):
            fb = self._fallback_model(model)
            if fb is not None and MODELS[fb].route == ROUTE_CLOUD and w.req.local_only and cfg.data_policy_check:
                # единая проверка политики данных: local_only не уходит в облако даже при fallback
                w.policy_blocked = True
                fb = None
            if fb is not None:
                w.degraded = True
                fb_call = w.llm_call(fb, tokens_in, tokens_out, purpose=PURPOSE_FALLBACK, layer=LAYER_RELIABILITY,
                                     limit_s=limit, parent=parent, step=step)
                return fb_call, fb
        return call, model

    def _generate(self, w: _Work, model: str, tokens_in: int, tokens_out: int,
                  extra_mal: float) -> tuple[Optional[_Call], str]:
        """routing_attempts x (structured: retry при ошибках / repair битого JSON) x reliability."""
        cfg = self.config
        last: Optional[_Call] = None
        last_used = model
        for r in range(cfg.routing_attempts):
            if r > 0:
                if self._deadline_passed(w):
                    break
                w.attempts[LAYER_ROUTING] += 1
            purpose, layer = (PURPOSE_ANSWER, None) if r == 0 else (PURPOSE_RETRY, LAYER_ROUTING)
            call: Optional[_Call] = None
            used = model
            for s in range(cfg.structured_attempts):
                if s > 0:
                    if self._deadline_passed(w):
                        break
                    w.attempts[LAYER_STRUCTURED] += 1
                if call is not None and call.ok and call.malformed:
                    # repair битого JSON: короткий запрос с ошибкой или весь контекст заново
                    rin = (tokens_in + call.tokens_out + 300 if cfg.repair_full_context
                           else _STATIC_PREFIX_TOKENS + call.tokens_out + 350)
                    call, used = self._reliability(w, used, rin, tokens_out, purpose=PURPOSE_REPAIR,
                                                   layer=LAYER_STRUCTURED, extra_mal=extra_mal * 0.5)
                else:
                    if s > 0:
                        purpose, layer = PURPOSE_RETRY, LAYER_STRUCTURED
                    call, used = self._reliability(w, model, tokens_in, tokens_out, purpose=purpose,
                                                   layer=layer, extra_mal=extra_mal)
                if call is not None:
                    last, last_used = call, used
                self._structured_span(w, call)
                if call is not None and call.ok and not call.malformed:
                    return call, used
                if call is None or not call.ok:
                    if not cfg.structured_retry_on_errors:
                        break
        return last, last_used

    def _structured_span(self, w: _Work, call: Optional[_Call]) -> None:
        if call is None or not call.ok:
            return
        start = w.t
        w.t += _STRUCTURED_S
        w.span("structured.validate", STAGE_STRUCTURED, start, w.t, kind=KIND_VALIDATION,
               error=ERR_MALFORMED_JSON if call.malformed else None)

    # --- агент ---------------------------------------------------------------------------
    def _handle_agent(self, w: _Work) -> Outcome:
        cfg, req = self.config, w.req
        complexity = self._complexity(w)
        model = self._route(req, complexity)
        slack_dom = _slack_dominance(self._weights, w.faults.get(FAULT_SOURCE_WEIGHT_DRIFT, 0.0))
        start = w.t
        w.t += _ROUTING_S
        w.span("routing", STAGE_ROUTING, start, w.t, kind=KIND_ROUTING,
               attrs={ATTR_ROUTING_COMPLEXITY: round(complexity, 4), ATTR_ROUTING_DECISION: model,
                      ATTR_ROUTE: MODELS[model].route})
        retrieval_ok = w.u[_U_VDB] >= w.faults.get(FAULT_VECTOR_DB_DOWN, 0.0)
        if not retrieval_ok:
            w.degraded = True
        needed = 3 + int(w.u[_U_STEPS] * 5)
        looping = w.faults.get(FAULT_AGENT_PAGINATION_LOOP, 0.0) > 0
        pages = _PAGINATION_PAGES if looping else 0
        total_steps = needed + pages
        agent_start = w.t
        agent_sid = ""
        if w.record:
            # заранее резервируем id агентного span: дочерние шаги ссылаются на него
            w._n_spans += 1
            agent_sid = f"{req.request_id}-s{w._n_spans}"
        stop: Optional[str] = None
        steps = 0
        no_progress = 0
        agent_cost = 0.0
        last_call: Optional[_Call] = None
        while True:
            if steps >= total_steps:
                stop = "done"
                break
            if steps >= cfg.agent_max_steps:
                stop = "max_steps"
                break
            if cfg.agent_budget_rub is not None and agent_cost >= cfg.agent_budget_rub:
                stop = "budget"
                break
            if cfg.agent_loop_guard == GUARD_PROGRESS and no_progress >= cfg.agent_progress_window:
                stop = "loop_guard"
                break
            if w.t >= w.deadline:
                stop = "timeout"
                break
            steps += 1
            step_start = w.t
            step_sid = ""
            if w.record:
                w._n_spans += 1
                step_sid = f"{req.request_id}-s{w._n_spans}"
            tin = min(_AGENT_IN_CAP, _AGENT_IN_BASE + _AGENT_IN_PER_STEP * steps) + req.prompt_tokens
            tout = int(_OUT_TOKENS[REQ_AGENT][0] + w.rng.random() * 80)
            before = sum(w.cost.values())
            call, model_used = self._reliability(w, model, tin, tout, purpose=PURPOSE_AGENT_STEP, layer=None,
                                                 extra_mal=0.0, parent=step_sid or None, step=steps)
            last_call = call
            if call is None or not call.ok:
                self._close_step(w, step_sid, agent_sid, step_start, steps, error=call.error_kind if call else None)
                stop = "error"
                break
            model = model_used
            # инструмент: обычный шаг двигает задачу, страница пагинации — нет
            paging = looping and needed <= steps < needed + pages
            tool = "jira.search_issues" if paging else ("confluence.search" if steps % 2 else "jira.get_issue")
            tool_s = _AGENT_TOOL_S[0] + (_AGENT_TOOL_S[1] - _AGENT_TOOL_S[0]) * w.rng.random()
            tool_start = w.t
            w.t += tool_s
            w.charge(COST_TOOLS, TOOL_CALL_RUB)
            if w.record:
                w.span(f"tool.{tool}", STAGE_TOOL, tool_start, w.t, parent=step_sid, kind=KIND_TOOL,
                       attrs={ATTR_TOOL_NAME: tool, ATTR_AGENT_STEP: steps, ATTR_COST_RUB: TOOL_CALL_RUB})
            else:
                w.stage_only(STAGE_TOOL, tool_s)
            no_progress = no_progress + 1 if paging else 0
            agent_cost += sum(w.cost.values()) - before
            self._close_step(w, step_sid, agent_sid, step_start, steps, error=None)
        if w.record:
            w.spans.append(Span(name="agent", trace_id=w.trace_id, span_id=agent_sid, parent_id=w.root_id,
                                start_time=agent_start, end_time=w.t,
                                status=STATUS_OK if stop == "done" else STATUS_ERROR,
                                error=None if stop == "done" else stop,
                                attributes={ATTR_SPAN_KIND: KIND_OTHER, ATTR_STAGE: STAGE_AGENT,
                                            ATTR_AGENT_STEP: steps}))
        if stop == "done":
            p = _quality(cfg, model, req, w.faults, retrieval_ok, slack_dom)
            return self._finish(w, status=STATUS_OK_, error=None, model=model, p=p, retrieval_ok=retrieval_ok,
                                slack_dom=slack_dom, top_source=None, cache_hit=False,
                                ttft_at=last_call.ttft_at if last_call else None, end=w.t,
                                agent_steps=steps, agent_stop=stop)
        if stop == "error":
            error = last_call.error_kind if last_call else ERR_PROVIDER
            status = STATUS_ERROR_
        elif stop == "timeout":
            error, status = ERR_TIMEOUT, STATUS_TIMEOUT
        else:
            error = {"max_steps": ERR_AGENT_MAX_STEPS, "budget": ERR_AGENT_BUDGET,
                     "loop_guard": ERR_AGENT_LOOP_GUARD}[stop]
            status = STATUS_ERROR_
        return self._finish(w, status=status, error=error, model=model, p=0.0, retrieval_ok=retrieval_ok,
                            slack_dom=slack_dom, top_source=None, cache_hit=False, ttft_at=None, end=w.t,
                            agent_steps=steps, agent_stop=stop)

    def _close_step(self, w: _Work, step_sid: str, agent_sid: str, start: float, step: int,
                    error: Optional[str]) -> None:
        if not w.record:
            return
        w.spans.append(Span(name="agent.step", trace_id=w.trace_id, span_id=step_sid, parent_id=agent_sid,
                            start_time=start, end_time=w.t, status=STATUS_ERROR if error else STATUS_OK,
                            error=error, attributes={ATTR_SPAN_KIND: KIND_AGENT_STEP, ATTR_STAGE: STAGE_AGENT_STEP,
                                                     ATTR_AGENT_STEP: step}))

    # --- завершение: качество, HITL, статус, трейс ------------------------------------
    def _finish(self, w: _Work, *, status: str, error: Optional[str], model: Optional[str], p: float,
                retrieval_ok: bool, slack_dom: float, top_source: Optional[str], cache_hit: bool,
                ttft_at: Optional[float], end: float, agent_steps: int, agent_stop: Optional[str],
                p_belief: Optional[float] = None) -> Outcome:
        cfg, req = self.config, w.req
        backend_end = end
        # пользователь видит таймаут, если бэкенд закончил позже дедлайна (или упёрся в него)
        if status in (STATUS_OK_, STATUS_ERROR_) and (
                backend_end > w.deadline + 1e-9 or (error == ERR_TIMEOUT and backend_end >= w.deadline - 1e-9)):
            status, error = STATUS_TIMEOUT, ERR_TIMEOUT
        if status != STATUS_OK_:
            p = 0.0
        correct = status == STATUS_OK_ and w.u[_U_CORRECT] < p
        # confidence: самооценка по «известному системе» качеству (у устаревшего кэша — по свежему)
        belief = p if p_belief is None else p_belief
        believed_correct = w.u[_U_CORRECT] < belief
        noise = (w.u[_U_CONF] - 0.5) * 0.2
        confidence = min(1.0, max(0.0, 0.2 + 0.6 * belief + (0.12 if believed_correct else -0.25) + noise))
        if status != STATUS_OK_:
            confidence = 0.0
        user_end = min(backend_end, w.deadline)
        latency = user_end - w.t0
        # HITL
        needs_review = (status == STATUS_OK_ and FLAG_HITL in cfg.feature_flags and confidence < cfg.hitl_threshold)
        review_wait = 0.0
        auto_approved = False
        if needs_review:
            review_wait = _REVIEW_WAIT_BASE_S * (0.5 + w.u[_U_REVIEW]) + \
                _REVIEW_BACKLOG_EXTRA_S * w.faults.get(FAULT_REVIEW_BACKLOG, 0.0)
            if cfg.hitl_auto_approve_s is not None and review_wait > cfg.hitl_auto_approve_s:
                auto_approved = True
            else:
                w.charge(COST_HUMAN_REVIEW, REVIEW_COST_RUB)
            hstart = w.t
            w.t += _HITL_ENQUEUE_S
            w.span("hitl.enqueue", STAGE_HITL, hstart, w.t, attrs={ATTR_NEEDS_REVIEW: True})
            backend_end = max(backend_end, w.t)
            if req.interactive:
                user_end = min(backend_end, w.deadline)
                latency = user_end - w.t0
        model_spec = MODELS.get(model) if model else None
        versions = {"config": self.config_version, "index": cfg.index_version, "embedding": cfg.embedding_model_index,
                    "prompt": cfg.prompt_version, "model": model}
        cost = dict(w.cost)
        total_cost = sum(cost.values())
        trace = None
        if w.record:
            root_attrs = {
                ATTR_SPAN_KIND: KIND_REQUEST, ATTR_STAGE: STAGE_API, ATTR_REQUEST_ID: req.request_id,
                ATTR_TENANT: req.tenant, ATTR_REQUEST_CLASS: req.request_class, ATTR_SLICE: req.topic,
                ATTR_DATA_CLASS: req.data_class, ATTR_CONFIG_VERSION: self.config_version,
                ATTR_INDEX_VERSION: cfg.index_version, ATTR_EMBEDDING_MODEL: cfg.embedding_model_index,
                ATTR_PROMPT_VERSION: cfg.prompt_version, ATTR_CACHE_HIT: cache_hit,
                ATTR_PREFIX_CACHE_HIT: w.prefix_hit, ATTR_DEGRADED: w.degraded, ATTR_STATUS: status,
                ATTR_COST_RUB: total_cost, ATTR_WASTED_TOKENS: w.wasted,
                ATTR_POLICY_VIOLATION: w.violation, ATTR_NEEDS_REVIEW: needs_review,
                ATTR_ACTIVE_FAULTS: ",".join(sorted(w.faults)), ATTR_INPUT_TOKENS: w.tokens_in,
                ATTR_OUTPUT_TOKENS: w.tokens_out, ATTR_REQUEST_MODEL: model, ATTR_TOP_SOURCE: top_source,
            }
            if error:
                root_attrs[ATTR_ERROR_KIND] = error
            root_end = user_end if req.interactive else backend_end
            root = Span(name="request", trace_id=w.trace_id, span_id=w.root_id, parent_id=None,
                        start_time=w.t0, end_time=root_end,
                        status=STATUS_OK if status == STATUS_OK_ else STATUS_ERROR,
                        error=error, attributes={k: v for k, v in root_attrs.items() if v is not None})
            trace = Trace(trace_id=w.trace_id, spans=[root] + w.spans)
        return Outcome(
            request_id=req.request_id, tenant=req.tenant, request_class=req.request_class, topic=req.topic,
            status=status, error_kind=error, correct=correct, p_correct=round(p, 6),
            confidence=round(confidence, 6), model=model, route=model_spec.route if model_spec else None,
            degraded=w.degraded, escalated=w.escalated, llm_calls=w.llm_calls, attempts=dict(w.attempts),
            latency_s=round(latency, 6),
            ttft_s=round(ttft_at - w.t0, 6) if ttft_at is not None and status == STATUS_OK_ else None,
            stage_latency={k: v for k, v in w.stage.items() if v > 1e-12},
            tokens_in=w.tokens_in, tokens_out=w.tokens_out, wasted_tokens=w.wasted, cost=cost,
            cost_rub=total_cost, cache_hit=cache_hit, prefix_cache_hit=bool(w.prefix_hit),
            needs_review=needs_review, auto_approved=auto_approved, review_wait_s=round(review_wait, 3),
            data_policy_violation=w.violation, agent_steps=agent_steps, agent_stop=agent_stop,
            top_source=top_source, versions=versions, active_faults=tuple(sorted(w.faults)), trace=trace,
        )


# =============================================================================== сводка


@dataclass(frozen=True)
class RunSummary:
    """Сводка прогона. Задержки — по interactive-запросам (simple/rag/multi_hop), все статусы."""

    n: int
    accuracy: float                  # доля правильных ответов (ошибки и таймауты — неправильные)
    expected_accuracy: float         # среднее p_correct: та же метрика без шума выборки
    by_slice: dict                   # {срез: accuracy}
    by_class: dict                   # {класс: accuracy}
    by_tenant: dict                  # {тенант: accuracy}
    expected_by_slice: dict          # {срез: среднее p_correct}
    expected_by_class: dict          # {класс: среднее p_correct}
    slice_counts: dict
    latency_p50_s: float
    latency_p95_s: float
    latency_p95_all_s: float         # по всем запросам, включая agent/batch
    ttft_p95_s: float
    mean_cost_rub: float
    cost_by_component: dict          # {COST_*: средние ₽ на запрос}
    total_cost_rub: float
    error_rate: float                # доля статусов != ok
    timeout_rate: float
    status_counts: dict
    degraded_rate: float
    policy_violations: int
    review_rate: float
    auto_approved: int
    escalation_rate: float
    llm_calls_per_request: float
    max_llm_calls: int
    wasted_tokens: int
    cache_hit_rate: float
    prefix_cache_hit_rate: float     # по запросам, дошедшим до LLM

    def accuracy_of(self, slice_name: str) -> float:
        return self.by_slice.get(slice_name, 0.0)


EvalSummary = RunSummary


def _acc(items: Sequence[Outcome]) -> float:
    return sum(1 for o in items if o.correct) / len(items) if items else 0.0


def _expected(items: Sequence[Outcome]) -> float:
    return sum(o.p_correct for o in items) / len(items) if items else 0.0


def summarize(outcomes: Sequence[Outcome]) -> RunSummary:
    """Сводка по списку Outcome (качество, p50/p95, стоимость по компонентам, ошибки, политика, ревью)."""
    outs = list(outcomes)
    n = len(outs)
    if n == 0:
        raise ValueError("no outcomes")
    groups: dict[str, dict[str, list[Outcome]]] = {"slice": {}, "class": {}, "tenant": {}}
    for o in outs:
        groups["slice"].setdefault(o.topic, []).append(o)
        groups["class"].setdefault(o.request_class, []).append(o)
        groups["tenant"].setdefault(o.tenant, []).append(o)
    inter = [o.latency_s for o in outs if o.interactive]
    ttfts = [o.ttft_s for o in outs if o.interactive and o.ttft_s is not None and not o.cache_hit]
    status_counts: dict[str, int] = {}
    for o in outs:
        status_counts[o.status] = status_counts.get(o.status, 0) + 1
    comp = {c: sum(o.cost.get(c, 0.0) for o in outs) / n for c in COST_COMPONENTS}
    total = sum(o.cost_rub for o in outs)
    llm_reqs = [o for o in outs if o.llm_calls > 0]
    return RunSummary(
        n=n,
        accuracy=_acc(outs),
        expected_accuracy=sum(o.p_correct for o in outs) / n,
        by_slice={k: _acc(v) for k, v in sorted(groups["slice"].items())},
        by_class={k: _acc(v) for k, v in sorted(groups["class"].items())},
        by_tenant={k: _acc(v) for k, v in sorted(groups["tenant"].items())},
        expected_by_slice={k: _expected(v) for k, v in sorted(groups["slice"].items())},
        expected_by_class={k: _expected(v) for k, v in sorted(groups["class"].items())},
        slice_counts={k: len(v) for k, v in sorted(groups["slice"].items())},
        latency_p50_s=percentile(inter, 50),
        latency_p95_s=percentile(inter, 95),
        latency_p95_all_s=percentile([o.latency_s for o in outs], 95),
        ttft_p95_s=percentile(ttfts, 95),
        mean_cost_rub=total / n,
        cost_by_component=comp,
        total_cost_rub=total,
        error_rate=sum(1 for o in outs if o.status != STATUS_OK_) / n,
        timeout_rate=sum(1 for o in outs if o.status == STATUS_TIMEOUT) / n,
        status_counts=status_counts,
        degraded_rate=sum(1 for o in outs if o.degraded) / n,
        policy_violations=sum(1 for o in outs if o.data_policy_violation),
        review_rate=sum(1 for o in outs if o.needs_review) / n,
        auto_approved=sum(1 for o in outs if o.auto_approved),
        escalation_rate=sum(1 for o in outs if o.escalated) / n,
        llm_calls_per_request=sum(o.llm_calls for o in outs) / n,
        max_llm_calls=max(o.llm_calls for o in outs),
        wasted_tokens=sum(o.wasted_tokens for o in outs),
        cache_hit_rate=sum(1 for o in outs if o.cache_hit) / n,
        prefix_cache_hit_rate=(sum(1 for o in llm_reqs if o.prefix_cache_hit) / len(llm_reqs)) if llm_reqs else 0.0,
    )
