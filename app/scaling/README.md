# Слой Deployment + Scaling — карта модулей

Курс 10 «Деплой LLM в production: очереди, autoscaling и GPU-инфраструктура». Слой Deployment + Scaling отвечает на вопросы «хватит ли ёмкости на пик»,
«что делать, когда очередь растёт быстрее, чем стартуют реплики», «какой запрос на какое железо и в какую реплику отправить», «когда можно переливать
в облако, а когда нельзя» и «как выкатить новую версию модели в самый нагруженный день и откатить её за секунды».
Теория, расчёты и разборы инцидентов — в уроках на Stepik, здесь только карта: где что лежит, как модули связаны и в каком порядке выполнять задания.

Все модули лежат в одном пакете `app/scaling/`. Рядом с ними живут манифесты и документы курса: `deploy/` (образ и Kubernetes) и `docs/runbooks/` (runbooks дежурного).
Реальных GPU, Kubernetes и сети здесь нет: флот, очереди и autoscaler описаны моделями и симуляторами, время виртуальное (`ManualClock` из `app/reliability/vtime.py`).

## Точка входа

`app/scaling/platform.py` не содержит собственных алгоритмов: он собирает готовые модули в один слой из конфигурации (`parse_platform_config`,
`build_platform`) и проводит через него сценарий «пиковый день» (`run_peak_day`): всплеск ×6 за 15 минут после рассылки, batch-тенант с миллионом документов,
выкатка новой версии модели с откатом. Все зависимости (часы, генератор случайных чисел, каталог бэкендов) приходят снаружи.

| Сценарий | Функция | Что делает |
|----------|---------|------------|
| Конфигурация | `parse_platform_config(raw) -> PlatformConfig` | словарь, YAML-строка или файл; неизвестный ключ или противоречие политик — `PlatformConfigError` с именем ключа |
| Сборка | `build_platform(config, scenario, clock=..., catalog=...) -> Platform` | пулы, сигналы, роутер, балансировщик, перелив, очередь, autoscaler, выкатка |
| Запрос | `Platform.handle(Arrival) -> RequestOutcome` | один интерактивный запрос проходит все слои; отказ и деградация — исход с причиной, а не исключение |
| Управление | `Platform.control(now_s)` | сигналы, autoscaler с warm pool, выкатка и откат |
| Batch | `Platform.submit_batch(...)`, `Platform.run_batch(...)` | задачи в очереди с fair scheduling; batch получает только свободную ёмкость |
| День | `run_peak_day(config, scenario) -> PeakDayReport` | SLO, стоимость GPU-часов, доля перелива, нарушения политик, прогресс batch, итог выкатки |

Исход запроса превращается в `StackResponse` стека надёжности курса 9 (`RequestOutcome.to_stack_response()`), а каталог бэкендов проверяется через `InferenceRegistry`
из `app/llm/registry.py`: слой подключается к `/query` через типы курса 9, а не через его реализации.

Тесты приёмки: `tests/test_scale_platform.py` (виртуальное время, без сети, GPU и Kubernetes).

## Порядок слоёв

Интерактивный запрос идёт сверху вниз, ответ и причина отказа возвращаются снизу вверх. Фоновые слои (очередь batch, autoscaler, выкатка, учёт денег)
работают на каждом шаге управления.

| Слой | Модуль | Что решает |
|------|--------|-----------|
| 1. Сигналы | `signals.py` | индекс насыщения пула вместо CPU и GPU utilization; состояние пула для всех слоёв ниже |
| 2. Роутер железа | `hardware_router.py` | какой пул (GPU или CPU) подходит модели, размеру входа и классу SLO |
| 3. Балансировщик | `load_balancer.py` | в какую реплику пула: least outstanding, power of two choices или prefix affinity |
| 4. Перелив | `spillover.py` | когда и каким данным разрешено уйти в облако, дневной бюджет, облегчённый ответ или очередь |
| 5. Очередь batch | `job_queue.py` (и `fair_scheduler.py`, `backlog.py`) | асинхронные задачи, честное деление ёмкости между тенантами, разбор backlog |
| 6. Autoscaler | `autoscaler.py` (и `predictive.py`) | число реплик по сигналам, прогноз известных событий и warm pool |
| 7. Выкатка | `rollout.py` | canary по ступеням, статистическое сравнение версий, откат |
| 8. Деньги | `fleet_cost.py` (и `lifecycle.py`) | reserved, on-demand и spot, стоимость прогрева и drain |

Три правила связывают слои между собой: перелив в облако включается только у насыщенного пула; персональные данные и тенанты из списка «только локально»
не уходят в облако ни при каком индексе насыщения; batch получает только ёмкость, оставшуюся после интерактивного трафика. Их и проверяет итоговый тест.

## `app/scaling/` — модули по урокам

### Раздел 1. Сигналы и ёмкость

| Урок | Файл | Назначение | Ключевые имена |
|------|------|------------|----------------|
| 1.1 | `surge_model.py` | модель всплеска: рост трафика, холодный старт, правила масштабирования | `TrafficProfile`, `FleetConfig`, `simulate_surge` |
| 1.2 | `capacity_plan.py` | от бенчмарка к числу реплик: goodput, N+1, зоны, чувствительность | `plan_capacity`, `PlanPolicy`, `apply_redundancy` |
| 1.3 | `signals.py` | сигналы перегрузки: индекс насыщения, гистерезис, больные реплики | `SignalTracker`, `ReplicaSnapshot`, `PoolReport` |

### Раздел 2. Очереди

| Урок | Файл | Назначение | Ключевые имена |
|------|------|------------|----------------|
| 2.1 | `queue_model.py` | теория очередей: Эрланг C, M/M/c, Поллачек-Хинчин, симулятор | `erlang_c`, `mmc_wait_quantile`, `simulate_queue` |
| 2.2 | `job_queue.py` | job API: дедлайны, идемпотентность, lease, dead letters | `JobQueue`, `JobSelector`, `create_jobs_router` |
| 2.3 | `fair_scheduler.py` | приоритеты, fair queuing по тенантам, квоты | `FairScheduler`, `Quota`, `jain_index` |
| 2.4 | `backlog.py` | разбор backlog: adaptive LIFO, CoDel, время восстановления | `AdaptiveLifoSelector`, `CoDelSelector`, `drain_time_s` |

### Раздел 3. Задержка

| Урок | Файл | Назначение | Ключевые имена |
|------|------|------------|----------------|
| 3.1 | `critical_path.py` | критический путь по трейсам, what-if и вклад стадий | `critical_path`, `analyze_traces`, `rank_opportunities` |
| 3.2 | `hedging.py` | хвостовая задержка: hedged requests, fan-out с частичным ответом | `hedged_call`, `fanout_partial`, `HedgeBudget` |
| 3.3 | `streaming_gateway.py` | SSE-стриминг: heartbeat, отмена генерации при отключении клиента | `sse_events`, `StreamReport`, `create_gateway_router` |
| 3.4 | `speculative.py` | speculative decoding: ускорение, порог принятия, когда не включать | `speedup`, `breakeven_alpha`, `recommend` |

### Раздел 4. Железо

| Урок | Файл | Назначение | Ключевые имена |
|------|------|------------|----------------|
| 4.1 | `hardware_router.py` | GPU или CPU: выбор пула по модели, входу и SLO | `route`, `PoolSpec`, `evaluate_traffic` |
| 4.2 | `gpu_planner.py` | выбор GPU и параллелизм: tensor parallel против реплик | `GpuSpec`, `evaluate`, `pareto_front` |
| 4.3 | `placement.py` | несколько моделей на одной карте: multi-LoRA, MIG, упаковка | `first_fit_decreasing`, `model_footprint`, `MIG_LAYOUTS` |

### Раздел 5. Контейнеры и Kubernetes

| Урок | Файл | Назначение | Ключевые имена |
|------|------|------------|----------------|
| 5.1 | `cold_start.py` | холодный старт реплики: образ, веса, прогрев, стратегии доставки | `cold_start`, `ColdStartReport`, `choose_strategy` |
| 5.2 | `lifecycle.py` | состояния реплики, probes, graceful drain | `ReplicaLifecycle`, `required_grace_period_s`, `build_probe_router` |
| 5.3 | `load_balancer.py` | балансировка LLM-трафика: prefix affinity с ограничением нагрузки | `PrefixAffinity`, `PowerOfTwoChoices`, `compare_balancers` |

### Раздел 6. Autoscaling

| Урок | Файл | Назначение | Ключевые имена |
|------|------|------------|----------------|
| 6.1 | `autoscaler.py` | autoscaling по правильным сигналам: окна, шаги, симуляция политик | `Autoscaler`, `AutoscalerConfig`, `simulate_fleet` |
| 6.2 | `predictive.py` | сезонный прогноз, известные события, warm pool | `fit_seasonal`, `warm_pool_size`, `replica_schedule` |
| 6.3 | `spillover.py` | перелив в облако: gate с гистерезисом, политика данных, бюджет | `SpillRouter`, `SpillPolicy`, `SpillBudget` |
| 6.4 | `fleet_cost.py` | reserved, on-demand и spot: стоимость флота и отзывы spot | `PriceBook`, `day_report`, `paid_not_ready_cost_rub` |

### Раздел 7. Система под нагрузкой

| Урок | Файл | Назначение | Ключевые имена |
|------|------|------------|----------------|
| 7.1 | `load_test.py` | нагрузочный тест целиком: открытая модель, coordinated omission | `run_load_test`, `class_breaches`, `detect_coordinated_omission` |
| 7.2 | `bottleneck.py` | узкие места вне GPU: пулы соединений, vector DB, закон Амдала | `profile_stages`, `analyze_capacity`, `scaling_roadmap` |
| 7.3 | `coalescing.py` | thundering herd и request coalescing | `Singleflight`, `StreamCoalescer`, `jittered_ttl` |

### Раздел 8. Безопасная выкатка

| Урок | Файл | Назначение | Ключевые имена |
|------|------|------------|----------------|
| 8.1 | `rollout.py` | canary и blue-green: ступени, интервалы, откат | `RolloutController`, `RolloutConfig`, `rollback_time_s` |
| 8.2 | `regions.py` | multi-region: отказ зоны, дефицит GPU, место данных | `plan_placement`, `simulate_zone_failure`, `survival_matrix` |

### Раздел 9. Эксплуатация и итоговый проект

| Урок | Файл | Назначение | Ключевые имена |
|------|------|------------|----------------|
| 9.1 | `capacity_review.py` | capacity review: запас по пулам, риски, действия, вердикт, алерты | `build_review`, `FleetReview`, `build_alert_rules` |
| 9.2 | `platform.py` | итоговый слой из конфигурации и сценарий «пиковый день» | `build_platform`, `Platform`, `run_peak_day` |

## `deploy/` и `docs/runbooks/`

| Урок | Путь | Назначение |
|------|------|------------|
| 5.1 | `deploy/inference/Dockerfile` | образ inference-реплики: многоступенчатая сборка, весов в образе нет, процесс без прав root |
| 5.1 | `deploy/inference/Dockerfile.dockerignore` | что не попадает в контекст сборки |
| 5.2 | `deploy/k8s/inference.yaml` | манифест inference: probes, preStop, grace period, GPU в ресурсах, PodDisruptionBudget |
| 9.1 | `docs/runbooks/traffic_surge_gpu.md` | runbook «всплеск трафика на GPU-кластере» |
| 9.1 | `docs/runbooks/queue_backlog.md` | runbook «рост backlog очереди» |

Проверки манифестов и runbooks: `tests/test_scale_deploy_dockerfile.py`, `tests/test_scale_deploy_inference.py`, `tests/test_scale_runbooks.py`.

## Что курс 10 подключает из прошлых курсов

| Что | Где было | Где используется |
|-----|----------|------------------|
| Метрики vLLM | `app/llm/vllm.py` (курс 9) | `signals.py`: `VllmLoad` превращается в `ReplicaSnapshot` |
| Бенчмарк и SLO inference | `app/llm/benchmark.py` (курс 9) | `capacity_plan.py` читает `BenchReport`, `load_test.py` использует `SLO` |
| Память и квантование | `app/llm/kv_cache.py`, `app/llm/quantization.py` (курс 9) | `gpu_planner.py`, `placement.py` |
| Протокол бэкенда | `app/llm/backend.py` (курс 9) | `streaming_gateway.py` стримит из любого `InferenceBackend` |
| Реестр бэкендов | `app/llm/registry.py` (курс 9) | `platform.py` проверяет имена бэкендов и ширину политики перелива по каталогу |
| Виртуальное время | `app/reliability/vtime.py` (курс 9) | очереди, жизненный цикл, выкатка, нагрузочный тест, `platform.py` |
| Типы запроса и ответа стека | `app/reliability/stack.py`, `app/reliability/slo.py` (курс 9) | `platform.py`: `StackRequest` на входе, `StackResponse` и исходы SLO на выходе |
| Трейсы и стадии | `app/observability/tracing.py`, `app/observability/latency.py` (курс 8) | `critical_path.py`, `bottleneck.py` |
| Алерты и серьёзность | `app/observability/quality_alerts.py`, `app/observability/usage.py` (курс 8) | `capacity_review.py` |

## Порядок заданий и зависимости

Часть модулей импортирует другие. Если тест падает с `NotImplementedError` внутри чужого файла, вернитесь к заданию того урока, чей файл указан в трейсбеке.
Чтобы не гадать, вот зависимости по фактическим импортам:

| Задание | Что нужно выполнить до него |
|---------|----------------------------|
| 1.1, 1.2, 1.3, 2.1, 2.2, 3.1, 3.2, 3.3, 3.4, 4.2, 5.1, 5.2, 7.1, 7.3, 8.1 | ничего из курса: модули самодостаточны |
| 2.3 и 2.4 | `job_queue.py` (2.2): планировщик и селекторы backlog работают поверх очереди |
| 4.1, 5.3, 6.3 | `signals.py` (1.3): типы `PoolReport`, `ReplicaSnapshot` и константы состояний |
| 4.3 | `gpu_planner.py` (4.2): тип `GpuSpec` |
| 6.1 | `signals.py` (1.3) и `surge_model.py` (1.1): типы отчёта пула и конфигурации флота |
| 6.2 | `autoscaler.py` (6.1) и `surge_model.py` (1.1) |
| 6.4 | `lifecycle.py` (5.2): константа времени drain |
| 7.2 | `critical_path.py` (3.1): `span_stage` |
| 8.2 | `capacity_plan.py` (1.2): `apply_redundancy` |
| 9.1 | `capacity_plan.py` (1.2), `load_test.py` (7.1), `signals.py` (1.3): готовые структуры; функции этих уроков тесты не вызывают |
| 9.2 | `signals.py` (1.3), `job_queue.py` (2.2), `fair_scheduler.py` (2.3), `backlog.py` (2.4), `hardware_router.py` (4.1), `lifecycle.py` (5.2), `load_balancer.py` (5.3), `autoscaler.py` (6.1), `predictive.py` (6.2), `spillover.py` (6.3), `fleet_cost.py` (6.4), `rollout.py` (8.1); `surge_model.py` (1.1) нужен только как импорт |

Итоговый проект собирает слой из тех же модулей, поэтому выполнять его стоит последним. Задания курса 9 для него выполнять не нужно: слою достаточно типов
`StackRequest`, `StackResponse` и констант `app/reliability/slo.py`.

## Как запускать тесты курса

Все тесты курса работают без сети, GPU и Kubernetes: время виртуальное, нагрузка и флот смоделированы, очереди и autoscaler работают в памяти.

```
pytest tests -q -m unit -k "test_scale_"
pytest tests/test_scale_platform.py -v         # итоговый слой и сценарий «пиковый день»
pytest tests/test_scale_readme_map.py -v       # карта модулей этого README
```

Состояние репозитория после курса помечено тегом `v10.0-scaling`: его ставит сопровождающий репозитория курса, студенту тег создавать не нужно.
