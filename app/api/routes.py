"""API routes — async implementation, Course 1 M3 L2 + background ingestion M4 L2.

M3 L2: refactored POST /query from sync to async.
M4 L2: added POST /ingest (202 Accepted + BackgroundTasks) and GET /ingest/{task_id}.
"""
import asyncio
import time
import uuid

import httpx
from fastapi import APIRouter, BackgroundTasks
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.rag.retriever import RAGRetriever

router = APIRouter()

# Async HTTP client — does NOT block the worker thread.
# Initialise in FastAPI lifespan; here it's a module-level stub.
_async_client: httpx.AsyncClient | None = None

# TODO (c05 lesson 1.4): импортировать Router, RouteRequest, route_safely из app.routing.router
# и создать маршрутизатор уровня модуля: _router = Router()

# TODO (c05 lesson 2.2): импортировать PromptParts, account_request из app.routing.cost_breakdown,
# CostCalculator, DEFAULT_PRICES из app.routing.cost и DEFAULT_MODEL из app.routing.router,
# создать калькулятор уровня модуля: _cost_calculator = CostCalculator(DEFAULT_PRICES)

# TODO (c05 lesson 4.1): импортировать select_path из app.routing.paths, а run_pipeline, PipelineResult
# из app.routing.fast_path (если _router из урока 1.4 ещё не создан — создайте его, см. TODO выше).

# TODO (c05 lesson 5.1): выбор инструмента (app/routing/tools.py, app/routing/tool_guard.py).
#   1. Импортируйте ToolRouter, ToolCall, authorize_call, on_tool_failure и оберните маршрутизатор:
#      _router = ToolRouter(Router(), intent_of=lambda text: _classifier.predict(text).intent)
#      (обученный классификатор из урока 3.3; пока его нет — intent_of=lambda text: None: безопасный набор).
#   2. decision, selection = _router.route_with_tools(RouteRequest(text=..., user_id=...)); tool попадает в
#      decision.tool, а selection.allowed — единственный набор, который можно описать модели.
#   3. Любой вызов, который предложила модель, проходит authorize_call до обращения к системе-источнику.
#   4. Выбор инструмента идёт РАНЬШЕ выбора пути (урок 4.1): запрос к кадровой системе или Jira не нуждается
#      в поиске по базе знаний. Согласование путей с инструментами — урок 5.3 (каскад).

# TODO (c05 lesson 4.2): измерение задержек по путям и моделям (app/routing/latency_metrics.py).
#   1. Создайте рекордер на весь процесс: LATENCY_RECORDER = LatencyRecorder() (импорт из app.routing.latency_metrics).
#   2. Подключите промежуточный слой в app/main.py, сразу после app.include_router(...):
#        app.add_middleware(LatencyMiddleware, recorder=LATENCY_RECORDER)
#      Он берёт метки из заголовков ответа, поэтому /query должен возвращать X-Path (урок 4.1),
#      X-Model (decision.model) и X-Request-Class (decision.request_class или "unknown").
#   3. Добавьте GET /metrics/latency: LATENCY_RECORDER.summary(group_by=("path", "model")) в виде списка
#      объектов {"path", "model", "count", "ttft", "total", "reliable"}; ключи-кортежи в JSON не годятся.
#      В реальной системе вместо этого экспортируйте гистограммы в Prometheus или VictoriaMetrics.

# TODO (c05 lesson 4.3): бюджеты задержки, потоковый вывод и учёт брошенных запросов
#   (app/routing/latency_budget.py и app/routing/streaming.py).
#   1. Создайте на весь процесс ABANDONMENT_LEDGER = AbandonmentLedger().
#   2. Добавьте POST /query/stream: StreamingResponse(stream_events(...), media_type="text/event-stream",
#      headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}) — без этого прокси копит ответ целиком.
#      Источники: stage_names — названия стадий по мере выполнения конвейера, tokens — потоковый ответ модели
#      (пока заглушка), is_disconnected=request.is_disconnected, on_abandon — запись в ABANDONMENT_LEDGER
#      со статусом STATUS_ABANDONED; завершённый ответ записывается со статусом STATUS_COMPLETED.
#   3. Раз в HEARTBEAT_INTERVAL_S секунд без событий отправляйте HEARTBEAT_COMMENT (прокси рвёт молчащее соединение).
#   4. Добавьте GET /metrics/abandonment: ABANDONMENT_LEDGER.summary() списком объектов
#      {"path", "request_class", "count", "abandoned", "rate", "seen_nothing_share"}.
#   5. Бюджет маршрута берите через budget_for(path_decision.path, decision.request_class); вердикт
#      check_budget(...) пишите в журнал рядом с задержкой. Текст вопроса в журнал не пишите.

# TODO (c05 lesson 4.4): защита от коллапса задержек (app/routing/latency_guard.py).
#   1. На весь процесс создайте GUARD_WINDOW = SlidingWindowLatency(time.monotonic) и ограничители параллелизма
#      GUARD_LIMITERS: small-local — 16, mid-domestic — 6 из квоты 10 (остальные 4 слота — соседям по договору),
#      strong-default — 8, везде max_waiting равен limit. Замены: ALTERNATIVES = {"mid-domestic": ["strong-default"],
#      "strong-default": ["mid-domestic"], "small-local": ["mid-domestic"]}. GUARD = LatencyGuard(...).
#   2. В начале /query создайте Deadline.from_budget(budget_for(path, class).total_s, time.monotonic) по бюджету из
#      урока 4.3 (если пришёл заголовок DEADLINE_HEADER — Deadline.from_header, меньший из двух сроков).
#   3. После выбора пути и ПЕРЕД вызовом модели: decision = GUARD.decide(model, deadline, reserve_s=<время стадий
#      после ответа модели>, priority=...). Для ACTION_SHED верните 503 с заголовком Retry-After и без повтора на клиенте;
#      для ACTION_REROUTE подставьте decision.model и запишите причину в журнал и в заголовок X-Guard-Reason.
#   4. Слот: limiter.try_acquire() (или enter_queue + ожидание не дольше decision.wait_s), release() в finally.
#      Таймаут вызова — deadline.timeout_for(reserve_s, cap_s=LLM_TIMEOUT), а не константа LLM_TIMEOUT.
#   5. После вызова: GUARD_WINDOW.observe(model, длительность, timed_out=...) — в том числе для оборванных по таймауту.
#   6. Страхующий запрос (по желанию): если первого токена нет к hedge_after_s (бюджет TTFT 2,5 с для среднего класса)
#      и HedgeBudget.allow_hedge() — запустите вызов к замене, возьмите первый ответ и отмените второй вызов.
#   7. GET /metrics/guard: по каждой модели count, p50, p95, timeout_share окна, in_flight, waiting.

# TODO (c05 lesson 6.1): запасные модели при отказе провайдера (app/routing/fallback.py, fallbacks.yaml).
#   1. На весь процесс: FALLBACKS = load_fallbacks(); FALLBACK_STATS = FallbackStats(). Единственный источник цепочек:
#      словарь замен защиты задержки (ALTERNATIVES из урока 4.4) собирайте из FALLBACKS, а не пишите второй раз.
#   2. Маршрутизатор при сбое возвращает безопасную модель: route_safely(_router, request, safe_model=SAFE_MODEL).
#   3. Вызов модели оберните в call_with_fallback(FALLBACKS.chain_for(decision.model), call, admit=make_admit(
#      policy_router, route_request, decision), relaxable=RELAXABLE if <у уровня allow_relax> else (),
#      remaining_s=deadline.remaining, specs=..., input_chars=..., output_tokens=...). call(model, timeout_s) — ваш
#      клиент модели: таймаут вызова берите из аргумента, а не из константы LLM_TIMEOUT.
#   4. Результат: result.ok -> ответ; result.degraded -> заголовки "X-Model": result.model, "X-Fallback-From": основная,
#      DEGRADED_NOTICE в начало ответа, reason решения += ";" + result.reason; FALLBACK_STATS.record(result).
#   5. Не ok: stop_code -> честный отказ (503 или 400 по смыслу кода); иначе действие exhausted_action(
#      result.exhausted_codes, FALLBACKS.exhausted): ocr_local, queue_async (ответ 202 — как асинхронный путь урока 4.1)
#      или honest_refusal. Коды auth и insufficient_balance — сразу тревога дежурному.
#   6. GET /metrics/routing: добавьте FALLBACK_STATS.snapshot().

# TODO (c05 lesson 6.2): повторы на той же модели (app/routing/retry.py). Повторяет ТОЛЬКО этот слой.
#   1. SDK провайдера: max_retries=0 (урок 2.2). Прокси и балансировщик перед провайдером: повторов нет. Мобильный клиент
#      не повторяет автоматически: на 503 он получает Retry-After и показывает кнопку «Повторить».
#   2. На весь процесс: RETRY_BUDGETS = make_budgets([...модели из fallbacks.yaml...]) (10% и запас 10 на провайдера),
#      RETRY_POLICY = RetryPolicy(), RETRY_STATS = RetryStats(). Старый декоратор повторов в клиенте модели удалите.
#   3. Вместо call_with_fallback(...) из шага 6.1 вызовите call_with_retries_and_fallback(chain, call, budgets=RETRY_BUDGETS,
#      policy=RETRY_POLICY, remaining_s=deadline.remaining, stats=RETRY_STATS, expected_call_s=<время вызова по модели и классу>,
#      idempotent=<True для чтения, False для инструментов с побочным эффектом>, <остальные аргументы как в 6.1>).
#   4. Retry-After из ответа провайдера разберите parse_retry_after(...) и положите в ProviderError.retry_after_s.
#   5. Потоковый ответ: после первого отправленного события token ошибку оберните в PartialResponseError(delivered_chars=...):
#      клиенту уходит событие error и done, повтора нет.
#   6. result.reason уже содержит retried:<модель>:<n>; GET /metrics/routing: добавьте RETRY_STATS.snapshot() и
#      снимки бюджетов (budget.snapshot() по моделям).

# TODO (c05 lesson 6.3): режимы работы (app/routing/modes.py): normal / degraded / emergency.
#   1. На весь процесс: MODES = ModeController(). Раз в 10 секунд фоновая задача собирает ModeSignals из окон: доля
#      запасных (FALLBACK_STATS, урок 6.1), доля собственных 503, latency_ratio (окно защиты задержки, урок 4.4),
#      retry_denied (RETRY_BUDGETS, урок 6.2), состояние бюджета (урок 3.4), dependencies_down (проверка векторного
#      поиска и кадровой системы) -> MODES.evaluate(signals).
#   2. После выбора пути (урок 4.1) и до вызова модели: mode_decision = apply_mode(decision, MODES.mode, tier, path=path,
#      feature=<"async_report" / "photo_recognition" / None>, unhealthy_models=<модели с заменой от защиты задержки>).
#      ACTION_QUEUE -> ответ 202 и очередь (как асинхронный путь); ACTION_REFUSE -> 503 с notice; ACTION_SERVE -> дальше
#      по mode_decision.retrieval, max_top_k, use_cache, max_output_tokens. notice — в начало ответа и событием status.
#   3. Ответ: заголовок "X-Mode": <режим>. Режим emergency/degraded без ручного включения — тревога дежурному.
#   4. Инструмент не ответил: source_unavailable(tool, last_success=<время последнего успешного чтения>, now=...) вместо
#      «молчаливого» поиска по документам. Режим всего сервиса из-за одной системы НЕ переключается.
#   5. GET /metrics/mode -> MODES.snapshot(); POST /admin/mode {mode, ttl_s} -> MODES.override(..., by=<кто вызвал>) только
#      для роли дежурного инженера; DELETE /admin/mode -> MODES.clear_override(...).

# TODO (c05 lesson 6.4): защита от каскадных сбоев через маршрутизацию (app/routing/cascade_guard.py).
#   1. На весь процесс: CAPACITIES = make_capacities() (ёмкость и квота перенаправления по моделям и пулам small-local),
#      BREAKERS = {модель: RouteBreaker(модель) для моделей из fallbacks.yaml}. Вызов цепочки: вместо
#      call_with_retries_and_fallback(...) — call_with_cascade_guard(chain, RetryingCaller(...), capacities=CAPACITIES,
#      breakers=BREAKERS, linger_s={"strong-default": <остаток генерации>, ...}, <остальное как в 6.1 и 6.2>).
#   2. Отмена (долг №5): при обрыве клиента (request.is_disconnected, код 499) и при таймауте вызова отправляйте отмену
#      провайдеру в фоне. Для «Тензорлайна» достаточно закрыть соединение; для «Невского шлюза» нужен явный вызов отмены
#      по X-Request-Id (протокол проверки — в тексте 3 урока). Пока отмена не подтверждена, linger_s у модели > 0.
#   3. LLM-уровень каскада (урок 5.3): CAPACITIES[POOL_ROUTER_LLM].try_acquire() — нет слота: пропустить уровень (сбой
#      уровня = «передал дальше»), не ждать. Распознавание текста — CAPACITIES[POOL_OCR]. Ответы малой — POOL_ANSWERS.
#   4. Возврат к восстановившейся модели — через RampController (10% -> 25% -> 50% -> 100%), здоровье ступеней берите
#      из результатов вызовов (report) и из пробного запроса раз в 5 секунд; advance() раз в секунду фоновой задачей.
#   5. Перед вызовом модели: tier в shed_tiers(CAPACITIES[модель].utilization) -> отказ/очередь по правилам урока 6.3
#      (честный отказ 503 + Retry-After: 30, а не ожидание). Очередь после аварийного режима разбирайте только в свободные
#      слоты (занятость ниже 50%) и с низким приоритетом: это второй пик нагрузки.
#   6. GET /metrics/cascade: снимки CAPACITIES и BREAKERS. Тревоги: предохранитель открыт > 2 мин; перебрасываемый трафик
#      упёрся в квоту > 1 мин; «зомби»-слотов больше 1 на модель.

# TODO (c05 lesson 7.1): обратная связь и перекалибровка порогов (app/routing/feedback.py, app/routing/recalibrate.py).
#   1. На весь процесс: LEDGER = FeedbackLedger(), COLLECTOR = FeedbackCollector(LEDGER, ReformulationDetector(<локальный
#      кодировщик из классификатора>), time.time). После выбора маршрута: COLLECTOR.on_request(user_id, request_id, текст,
#      model=<кто ответил>, request_class=..., intent=...). Текст запроса в журнал обратной связи не пишется (152-ФЗ).
#   2. POST /feedback {request_id, signal}: только 👍/👎 из интерфейса -> COLLECTOR.on_signal(...). Эскалацию («Ответить
#      точнее»), обращение к человеку, брошенный чат (урок 4.3) и копирование ответа присылают те же вызовом on_signal.
#   3. GET /metrics/feedback: LEDGER.stats(...) по маршрутам и LEDGER.degraded_keys(<базовые доли>). Тревога: маршрут
#      хуже базовой линии на 2 п.п. при >= 200 ответов; охват явной оценки (explicit_share) упал вдвое.
#   4. Недельное задание (понедельник 07:00 МСК, вне кода запроса): накопленная контрольная выборка 4 недель (только метки,
#      проверенные человеком) -> propose_thresholds(..., shadow_actions=<вердикты теневого прогона из урока 3.2>,
#      degraded_models=<модели из degraded_keys>) -> Proposal в очередь утверждения. Применяет только ThresholdStore.apply()
#      после approve() Марии Воронцовой; изменения - вне «ядра» недели (вторник-четверг 10:00-16:00); откат - rollback().

# TODO (c05 lesson 7.4): финальное подключение слоя маршрутизации к /query (app/routing/pipeline.py).
#   Все предыдущие TODO этого файла (1.4-7.1) сводятся к одной сборке; отдельные вызовы Router(), ToolRouter(...) и
#   т.д. в обработчике больше не нужны.
#   1. При старте приложения (lifespan): config = RoutingConfig(levels=<правила, классификатор, LLM-уровень>, intent_of=...,
#      personal_data_of=..., matrix=load_matrix(), book=load_policies(), profiles=load_profiles(),
#      fallbacks=load_fallbacks(), experiments=load_experiments(), ledger=<BudgetLedger>, dynamic=<DynamicRouter>);
#      STACK = build_stack(config); RUNTIME = make_runtime(("small-local", "mid-domestic", "strong-default")).
#      Раз в 10 секунд фоновая задача вызывает DYNAMIC.update() и обновляет STACK.policy.profiles (урок 7.3).
#   2. В POST /query: MODE = MODE_CONTROLLER.mode; result = serve(STACK, config, RUNTIME, RouteRequest(...), call,
#      mode=MODE, remaining_s=deadline.remaining). Клиент модели call(model, timeout_s) — единственное место, где
#      приложение обращается к провайдерам; SDK создаётся с max_retries=0 (урок 6.2).
#   3. Ответ строится по result.status: ok / template -> 200; queued -> 202 + result.notice; refused -> 503 + Retry-After: 30
#      (бюджет — 429/403 по политике). Заголовки берите из result.headers (X-Model — кто реально ответил).
#   4. Журнал одной строкой на запрос: request_id, tier, класс, X-Path, X-Mode, result.model, result.reason, время по стадиям.
#      Текст запроса, ответа и user_id в журнал не пишутся (152-ФЗ). Метрики и тревоги — по списку в app/routing/README.md.

# RAG retriever — stub from M2 L2; full async implementation in Course 2.
_retriever = RAGRetriever(index=[])

RETRIEVAL_TIMEOUT = 5.0   # seconds — vector DB should be fast
LLM_TIMEOUT = 30.0        # seconds — LLM can be slow


class QueryRequest(BaseModel):
    text: str
    # TODO (c08 lesson 7.3): добавить необязательное поле envelope: bool = False — клиент просит ответ-конверт.


# TODO (c08 lesson 7.3): конверт ответа (app/hitl/response_envelope.py). Добавить два помощника (имена — часть контракта тестов):
#   _assess_answer(query, primary_docs) -> tuple[ConfidenceResult, AnswerDecision]
#       profile = collect_uncertainty(query, retrieval_scores=[chunk.score for chunk in primary_docs])  (урок 6.1)
#       вернуть (ConfidenceScorer().score(profile), decide_answerability(profile))                      (уроки 6.1, 6.2)
#   _sources_from_docs(primary_docs) -> list[Source]   — Source(doc_id=chunk.source, title=chunk.source) для каждого чанка


async def _retrieve_primary(query: str) -> list[str]:
    """Primary retrieval from vector DB. Full implementation in Course 2."""
    # TODO (Course 2): replace with await rag_service.aretrieve(query, top_k=5)
    return _retriever.retrieve(query, top_k=5) if _retriever.index else []


async def _retrieve_metadata(query: str) -> dict:
    """Parallel metadata fetch (category, tags). Full implementation in Course 2."""
    # TODO (Course 2): replace with real metadata service call
    return {}


def _build_context(primary_docs: list, metadata: dict) -> str:
    """Combine retrieval results into LLM context string."""
    if not primary_docs:
        return ""
    chunks = [f"[Doc {i+1}] {chunk.text}" for i, chunk in enumerate(primary_docs)]
    return "\n\n".join(chunks)


@router.post("/query")
async def query(request: QueryRequest) -> JSONResponse:
    """POST /query — async (non-blocking).

    TODO (M3 L2): fill in the implementation steps below.
      1. Run _retrieve_primary and _retrieve_metadata concurrently via asyncio.gather()
         wrapped in asyncio.wait_for(..., timeout=RETRIEVAL_TIMEOUT).
      2. Build context from results.
      3. Call LLM via _async_client wrapped in asyncio.wait_for(..., timeout=LLM_TIMEOUT).
      4. Return JSONResponse with X-Response-Time-Ms header.
    """
    start = time.perf_counter()

    try:
        # TODO (c05 lesson 1.4): принять решение маршрутизации ДО поиска:
        #   decision = route_safely(_router, RouteRequest(text=request.text))
        # Пока решение только вычисляется (passthrough) и не влияет на ответ.
        # Модуль 5 курса 5: использовать decision.model при вызове LLM.

        # TODO (c05 lesson 4.1): выбрать путь обработки сразу после решения маршрутизатора:
        #   route_request = RouteRequest(text=request.text)
        #   path_decision = select_path(route_request, decision)
        #   - если path_decision.template не None — вернуть JSONResponse с этим ответом БЕЗ поиска и вызова модели;
        #   - FAST: не вызывать _retrieve_primary / _retrieve_metadata, использовать run_pipeline(...)
        #     с заглушкой генерации (пока нет настоящей LLM) и заголовком "X-Path": path_decision.path;
        #   - ASYNC: ответить 202 и task_id, как /ingest ниже (очередь задач — следующие уроки);
        #   - SLOW: оставить текущий код ниже; добавить в ответ заголовок "X-Path": "slow".
        # Ответ на неизвестный класс (passthrough) остаётся медленным путём, существующие тесты не меняются.

        # TODO (c05 lesson 4.2): добавить в каждый ответ /query заголовки для промежуточного слоя задержек:
        #   "X-Model": decision.model, "X-Request-Class": decision.request_class or "unknown".
        #   Для потокового ответа медленного пути промежуточный слой сам отличит время до первого токена
        #   от полного времени; считать задержку внутри обработчика не нужно.

        # Step 1: parallel retrieval — both sources run concurrently
        primary_docs, metadata = await asyncio.wait_for(
            asyncio.gather(
                _retrieve_primary(request.text),
                _retrieve_metadata(request.text),
                return_exceptions=False,
            ),
            timeout=RETRIEVAL_TIMEOUT,
        )

        # Step 2: build context — sync, instant
        context = _build_context(primary_docs, metadata)

        # Step 3: LLM call — depends on step 2
        # TODO (M3 L2): replace stub below with real async LLM call
        # answer = await asyncio.wait_for(
        #     _call_llm(f"{context}\n\n{request.text}"),
        #     timeout=LLM_TIMEOUT,
        # )
        answer = f"[stub] context={len(context)} chars, query={request.text[:50]}"

        # TODO (c05 lesson 2.2): записать в журнал разбивку стоимости запроса по составляющим:
        #   account_request(_cost_calculator, DEFAULT_MODEL,
        #                   PromptParts(rag=context, question=request.text), answer,
        #                   request_id=uuid.uuid4().hex)
        # Ответ и заголовки не меняются; account_request не бросает исключений, а тексты в журнал не пишет.
        # Когда появится вызов LLM: передать usage=TokenUsage(...) из ответа провайдера, а в PromptParts —
        # системную инструкцию, описания инструментов и историю диалога.

        # TODO (c08 lesson 7.3): если request.envelope — собрать конверт и вернуть его В ДОПОЛНЕНИЕ к старым полям:
        #   confidence, decision = _assess_answer(request.text, primary_docs)
        #   envelope = build_envelope(answer, confidence, decision=decision, sources=_sources_from_docs(primary_docs))
        #   content = {"answer": envelope.text, "status": "ok", "envelope": envelope.to_client_dict()}
        # Без envelope=true ответ остаётся прежним ({"answer", "status"}): существующие клиенты и тесты не меняются.
        # Вызов _assess_answer только внутри ветки envelope: сбой оценки не должен ломать обычные запросы.

        elapsed_ms = int((time.perf_counter() - start) * 1000)
        return JSONResponse(
            content={"answer": answer, "status": "ok"},
            headers={"X-Response-Time-Ms": str(elapsed_ms)},
        )

    except asyncio.TimeoutError:
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        return JSONResponse(
            status_code=504,
            content={"error": "Timeout exceeded", "status": "timeout", "retryable": True},
            headers={"X-Response-Time-Ms": str(elapsed_ms)},
        )

    except httpx.HTTPStatusError as exc:
        code = 429 if exc.response.status_code == 429 else 502
        return JSONResponse(
            status_code=code,
            content={"error": "LLM provider error", "status": "rate_limited" if code == 429 else "error",
                     "retryable": code == 429},
        )

    except Exception:
        return JSONResponse(
            status_code=500,
            content={"error": "Internal server error", "status": "error", "retryable": False},
        )


# ---------------------------------------------------------------------------
# Background ingestion — Course 1 M4 L2
# ---------------------------------------------------------------------------

# In-memory task store. Does NOT survive restarts — use Redis + TTL in production.
_task_store: dict[str, dict] = {}


class IngestRequest(BaseModel):
    doc_id: str
    content: str


async def _ingest_document(task_id: str, doc_id: str, content: str) -> None:
    """Background worker: chunk → embed (stub) → store. Updates task status in place.

    TODO (M4 L2): replace stub embedding with a real call to app/rag/retriever.py
    and persist chunks to a vector store.
    """
    _task_store[task_id]["status"] = "processing"
    try:
        chunks = [content[i:i + 100] for i in range(0, len(content), 100)]
        for _ in chunks:
            await asyncio.sleep(0.05)  # simulate embedding API latency per chunk
        _task_store[task_id] = {
            "status": "done",
            "result": {"chunks": len(chunks), "doc_id": doc_id},
        }
    except Exception as exc:
        _task_store[task_id] = {"status": "failed", "error": str(exc)}


@router.post("/ingest", status_code=202)
async def ingest(request: IngestRequest, background_tasks: BackgroundTasks) -> dict:
    """Accept a document for background ingestion.

    Returns HTTP 202 immediately with a task_id.
    Poll GET /ingest/{task_id} to track progress.

    TODO (M4 L2): wire _ingest_document to a real RAG pipeline
    instead of the stub embedding simulation.
    """
    task_id = str(uuid.uuid4())
    _task_store[task_id] = {"status": "pending"}
    background_tasks.add_task(_ingest_document, task_id, request.doc_id, request.content)
    return {"task_id": task_id, "status": "pending"}


@router.get("/ingest/{task_id}")
async def ingest_status(task_id: str) -> dict:
    """Return current status of an ingestion task.

    Status values: pending | processing | done | failed
    """
    return _task_store.get(task_id, {"status": "not_found"})
