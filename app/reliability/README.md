# Слой надёжности и локальный inference — карта модулей

Курс 9 «Надёжность LLM-систем: retry, circuit breaker, Ollama и vLLM». Слой надёжности отвечает на вопросы «что происходит с запросом, когда провайдер
медленный, ломается или перегружен», «как не дать одному сбою положить весь сервис» и «когда и какую локальную модель можно пускать на трафик».
Теория, расчёты и разборы инцидентов — в уроках на Stepik, здесь только карта: где что лежит, как модули связаны и в каком порядке выполнять задания.

Модули лежат в двух пакетах: `app/reliability/` (защиты вокруг вызова генерации, SLO, chaos-эксперименты, итоговый стек) и `app/llm/`
(inference-бэкенды, локальные серверы, ёмкость, квантование и eval-гейт локальных моделей).

## Точка входа

`app/reliability/stack.py`, класс `ReliabilityStack`, не содержит собственных защит: он собирает готовые модули в один стек из конфигурации
(`parse_stack_config`) и оборачивает вызов генерации (`generate`). Все зависимости (часы, генератор случайных чисел, провайдеры, реестр
inference-бэкендов, отчёт eval-гейта, контроллер режимов, tracer) приходят снаружи.

| Сценарий | Функция | Что делает |
|----------|---------|------------|
| Запрос | `ReliabilityStack.generate(StackRequest) -> StackResponse` | один запрос проходит все слои; отказ или деградация — не исключение, а ответ с причиной |
| Chaos | `stack_factory(settings, deps_for)` | фабрика `StackFactory` для `chaos.py`: стек собирается заново для каждого сценария |
| Game day | `run_game_day(settings, deps_for) -> GameDayReport` | прогон `standard_scenarios()`: SLO, доля деградированных ответов, срезы, сработавшие защиты |

Тесты приёмки: `tests/test_rel_stack.py` (фейковые провайдеры, виртуальное время, без сети и реальных серверов).

## Порядок слоёв

Запрос идёт сверху вниз; ответ и причина отказа возвращаются снизу вверх.

| Слой | Модуль | Что решает |
|------|--------|-----------|
| 1. Допуск | `admission.py` (и `adaptive_limit.py`) | пускать, ставить в очередь или отказать с `Retry-After`; лимит может быть адаптивным |
| 2. Дедлайн | `deadline.py` | общий срок запроса задаётся на входе и сужается по слоям; ожидание допуска и ступени лестницы тратят один бюджет |
| 3. Отсек | `bulkhead.py` | свой пул для каждого класса нагрузки: пакетная нагрузка не съедает слоты чата |
| 4. Лестница | `degradation.py` (и `fallback_quality.py`, `degraded_mode.py`) | какая ступень отвечает: основная модель, запасная, локальная, кэш, шаблон; допустимость по срезам и режимам |
| 5. Повторы | `retry_policy.py` | один владелец повторов, бюджет 10%, `Retry-After`, разрыв «разомкнутый breaker не повторяем» |
| 6. Breaker | `circuit_breaker.py` | разомкнуть цепь для сбойного провайдера, пускать пробные вызовы |
| 7. Бэкенд | `backend.py`, `registry.py` и адаптеры серверов | облачный провайдер или локальный inference-сервер |

Локальная квантованная модель вставляется в лестницу только для срезов, прошедших eval-гейт (`quant_gate.py`); учёт SLO (`slo.py`) ведётся по одному
исходу на пользовательский запрос.

## `app/reliability/` — защиты, SLO, chaos, итоговый стек

| Урок | Файл | Назначение | Ключевые имена |
|------|------|------------|----------------|
| — | `vtime.py` | инфраструктура: виртуальное время для тестов без реальных пауз | `ManualClock`, `run_virtual`, `now` |
| 1.1 | `incident_model.py` | модель каскадного отказа: закон Литтла, таймаут и исчерпание пула | `IncidentScenario`, `littles_law`, `analyze`, `simulate` |
| 1.2 | `faults.py` | фейковый провайдер с расписанием неисправностей для всех тестов курса | `FakeProvider`, `ByTime`, `ByProbability`, `ProviderFault` |
| 1.3 | `slo.py` | SLO, бюджет ошибок, burn rate, композиция надёжности | `AvailabilitySLO`, `BudgetTracker`, `chain_availability` |
| 2.1 | `deadline.py` | сквозной дедлайн и бюджеты стадий | `request_deadline`, `stage_budget`, `RequestDeadlineExceeded` |
| 2.2 | `stream_timeouts.py` | таймауты потока: первый токен, пауза между токенами, общий срок | `StreamLimits`, `guarded_stream`, `decide` |
| 2.3 | `retry_policy.py` | единая политика повторов с глобальным бюджетом | `GlobalRetryBudget`, `RetryExecutor`, `classify_for_retry` |
| 3.1 | `circuit_breaker.py` | circuit breaker по ключу «провайдер:модель» | `Breaker`, `BreakerRegistry`, `CircuitOpenError` |
| 3.2 | `bulkhead.py` | отсеки по классам нагрузки и распределение TPM-квоты | `Bulkhead`, `CompartmentConfig`, `TpmAllocator` |
| 4.1 | `degradation.py` | лестница деградации: модели, кэш, шаблон | `DegradationLadder`, `model_step`, `slo_outcome` |
| 4.2 | `fallback_quality.py` | матрица допустимости «ступень × срез» по eval | `rate_step`, `build_matrix`, `make_quality_filter` |
| 4.3 | `degraded_mode.py` | режимы деградации, kill switches, аудит | `DegradedModeController`, `KillSwitches`, `Signals` |
| 5.1 | `admission.py` | admission control: очередь, отказ, `Retry-After` | `AdmissionController`, `ConcurrencyLimit`, `AdmissionRejected` |
| 5.2 | `adaptive_limit.py` | адаптивный лимит (AIMD) и приоритетный load shedding | `AimdLimiter`, `LoadShedder`, `ShedConfig` |
| 5.3 | `chaos.py` | chaos-эксперименты: сценарии, гипотезы, отчёт, контракт фабрики стека | `ChaosScenario`, `standard_scenarios`, `StackFactory` |
| 8.3 | `stack.py` | итоговый стек надёжности из конфигурации и game day | `ReliabilityStack`, `parse_stack_config`, `run_game_day` |

## `app/llm/` — локальный inference

| Урок | Файл | Назначение | Ключевые имена |
|------|------|------------|----------------|
| 6.1 | `backend.py` | протокол inference-бэкенда, типы и ошибки, OpenAI-совместимый адаптер | `InferenceBackend`, `OpenAICompatBackend`, `BackendError` |
| 6.1 | `tco.py` | стоимость владения: свои GPU или облако, точка безубыточности | `compare`, `break_even`, `hybrid_monthly_cost_rub` |
| 6.2 | `ollama.py` | адаптер Ollama: холодный старт, `keep_alive`, контекст | `OllamaBackend`, `warm_up`, `PromptTooLongError` |
| 6.3 | `llamacpp.py` | адаптер llama.cpp server и структурированный вывод | `LlamaCppBackend`, `generate_structured` |
| 6.3 | `hardware.py` | оценка скорости и памяти по железу | `DEVICES`, `decode_estimate`, `fit_report` |
| 6.4 | `vllm.py` | адаптер vLLM, метрики Prometheus, оценка загрузки | `VllmBackend`, `assess_load`, `safe_gpu_memory_utilization` |
| 6.4 | `registry.py` | реестр бэкендов из конфигурации, выбор, health, ступень лестницы | `InferenceRegistry`, `BackendSpec`, `parse_config` |
| 7.1 | `batching.py` | симулятор статического, динамического и continuous batching | `simulate`, `compare_strategies`, `ServerConfig` |
| 7.2 | `kv_cache.py` | память: веса и KV cache, блочный аллокатор | `plan_memory`, `kv_bytes_per_token`, `BlockAllocator` |
| 7.3 | `prefix_cache.py` | prefix caching: ключи блоков, hit rate, TTFT | `PrefixCache`, `estimate_ttft_s`, `find_poisoners` |
| 7.3 | `benchmark.py` | нагрузочный бенчмарк inference: метрики, насыщение | `run_benchmark`, `find_saturation`, `SLO` |
| 8.1 | `quantization.py` | квантование: ошибка, форматы, поддержка рантаймами | `quantize`, `FORMATS`, `choose_format` |
| 8.2 | `quant_gate.py` | eval-гейт квантованной модели по срезам | `compare_eval_runs`, `evaluate_gate`, `needs_fallback` |

## Что курс 9 подключает из прошлых курсов

| Механизм | Где был | Где работает теперь |
|----------|---------|---------------------|
| Повторы запросов к модели | `app/routing/retry.py` (курс 5) | `retry_policy.py`: `RetryPolicy` курса 5 задаёт число попыток, бюджет и владелец повторов общие |
| Цепочка запасных моделей | `app/routing/fallback.py` (курс 5) | `degradation.py`: ступени лестницы вместо отдельных цепочек |
| Срок запроса и лимит параллелизма | `app/routing/latency_guard.py` (курс 5) | `deadline.py` и `admission.py` |
| Режимы normal / degraded / emergency | `app/routing/modes.py` (курс 5) | `degraded_mode.py`: режим несёт `routing_mode` курса 5 |
| Обратное давление очереди | `app/ingestion/backpressure_queue.py` (курс 3) | `admission.py` и `bulkhead.py` для запросов; очередь поглощения остаётся своей |
| Кэш ответов | `app/cache/response_cache.py` (курс 6) | ступень `cache_step` лестницы |
| Eval и срезы | `app/evaluation/slices.py`, `release_gate.py` (курс 8) | `fallback_quality.py` и `quant_gate.py` используют ту же логику срезов и интервалов |
| Tracing | `app/observability/tracing.py` (курс 8) | события breaker и стека пишутся в атрибуты span (`reliability.*`) |

## Как запускать тесты курса

Все тесты курса работают без сети и реальных серверов: время виртуальное (`run_virtual`), провайдеры фейковые (`FakeProvider`),
HTTP-адаптеры — на `httpx.MockTransport`.

```
pytest tests -q -m unit -k "test_rel_ or test_llm_"
pytest tests/test_rel_stack.py -v          # итоговый стек и game day
pytest tests/test_rel_readme_map.py -v     # карта модулей этого README
```

Что нужно выполнить до финального проекта (по фактическим импортам и вызовам `stack.py`): `faults.py` (1.2), `slo.py` (1.3), `deadline.py` (2.1),
`retry_policy.py` (2.3), `circuit_breaker.py` (3.1), `bulkhead.py` (3.2), `degradation.py` (4.1), `fallback_quality.py` (4.2), `degraded_mode.py` (4.3),
`admission.py` (5.1), `adaptive_limit.py` (5.2), `chaos.py` (5.3), `registry.py` (6.4), `quant_gate.py` (8.2). Модули `backend.py` (6.1) и `vllm.py` (6.4)
стеку нужны только как импорт. Остальные модули курса нужны для расчётов, бенчмарков и выбора железа, а не для стека.
