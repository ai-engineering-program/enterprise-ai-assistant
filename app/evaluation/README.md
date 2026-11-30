# Слой качества: evaluation, LLMOps, HITL и flywheel — карта модулей

Курс 8 «Оценка LLM и LLMOps: RAGAS, Langfuse, LLM-as-a-judge и A/B-тесты». Слой качества отвечает на вопросы «хорошо ли отвечает система»,
«не стало ли хуже», «кому передать, если система не уверена» и «как превратить жалобы в улучшения». Теория и разборы инцидентов — в уроках
на Stepik, здесь только карта: где что лежит, как модули связаны и в каком порядке выполнять задания.

Модули лежат в четырёх пакетах: `app/evaluation/` (оценка и релизы), `app/observability/` (трассировка, задержка, стоимость, алерты),
`app/hitl/` (неопределённость, эскалация, проверка людьми), `app/flywheel/` (обратная связь, разметка, цикл улучшения).

## Точка входа

`app/evaluation/quality_platform.py`, класс `QualityPlatform`, не содержит собственных правил качества: он вызывает модули курса и соединяет
их в два сценария. Все зависимости приходят снаружи (`PlatformDeps`), конфиг — `PlatformConfig`, время и идентификаторы инъектируются.

| Сценарий | Метод | Цепочка |
|----------|-------|---------|
| Один запрос | `handle(query) -> RequestResult` | трасса -> уверенность -> эскалация / проверка / ответ с конвертом -> выборка в online-оценку |
| Обратная связь | `submit_feedback`, `record_session`, `resolve_escalation` | отзыв и сессия привязаны к `trace_id`; решение оператора -> метка эксперта |
| Период | `report_period(start, end) -> PeriodReport` | агрегаты online-оценки -> алерты с версиями из журнала релизов -> дашборд -> бэклог flywheel -> сводка |

Тесты приёмки: `tests/test_eval_quality_platform.py` (fake-модель, fake-судья, fake-эмбеддер, без сети).

## `app/evaluation/` — оценка и релизы

| Урок | Файл | Назначение | Ключевые имена |
|------|------|------------|----------------|
| 1.1 | `cases.py` | контракты оценки: кейс, результат, версия системы, прогон | `EvalCase`, `CaseResult`, `MetricScore`, `SystemVersion`, `EvalRun` |
| 1.2 | `runner.py` | асинхронный прогон кейсов: кэш, бюджет, изоляция ошибок | `EvalRunner`, `Scorer`, `SystemOutput`, `RunnerConfig` |
| 1.3 | `metrics.py` | таксономия метрик и пирамида оценки | `MetricSpec`, `MetricRegistry`, `EvalPyramid`, `in_sample` |
| 2.1 | `datasets.py` | версионируемые датасеты, JSONL, diff, импорт инцидентов | `EvalDataset`, `DatasetStore`, `incident_to_case` |
| 2.2 | `slices.py` | срезы и покрытие: где прячется регрессия | `label_cases`, `build_coverage_matrix`, `slice_report` |
| 2.3 | `synthetic_cases.py` | синтетические и adversarial-кейсы, детектор утечек, holdout | `CaseGenerator`, `LeakDetector`, `split_holdout` |
| 3.1 | `rag_eval.py` | метрики RAG по компонентам и диагностика | `RagMetricSet`, `diagnose`, `chunk_metrics` |
| 3.2 | `judge.py` | LLM-as-judge: рубрики, pointwise и pairwise | `Rubric`, `Judge`, `JudgeVerdict` |
| 3.3 | `judge_calibration.py` | смещения судьи, согласие с экспертами, допуск судьи | `calibrate_judge`, `decide_admission`, `AdmissionDecision` |
| 3.4 | `hallucination.py` | groundedness на уровне утверждений | `check_answer`, `GroundednessReport`, `GroundednessScorer` |
| 3.5 | `agent_eval.py` | оценка траекторий агента, pass^k | `evaluate_agent`, `AgentSpec`, `pass_hat_k` |
| 4.1 | `regression.py` | регрессионный eval в CI, парное сравнение | `compare_runs`, `RegressionConfig`, `RegressionReport` |
| 4.2 | `release_gate.py` | реестры промптов и моделей, release gate, журнал релизов | `ReleaseGate`, `ReleaseCandidate`, `ReleaseLog`, `PromptRegistry` |
| 4.3 | `ab_analysis.py` | A/B-анализ: SRM, bootstrap, guardrails, решение | `srm_check`, `bootstrap_effect`, `decide`, `AbReport` |
| 4.4 | `online_eval.py` | выборка и online-оценка живого трафика, агрегаты по окнам | `OnlineSampler`, `OnlineEvaluator`, `OnlineAggregator`, `find_problem_results` |
| 9.4 | `quality_platform.py` | точка входа слоя качества (итоговый проект) | `QualityPlatform`, `PlatformDeps`, `RequestResult`, `PeriodReport` |

Рядом лежит `ragas_eval.py` из курса 2 (`RagasEvaluator`): курс 8 использует его как один из бэкендов в `rag_eval.py`.

## `app/observability/` — трассировка, задержка, стоимость, алерты

| Урок | Файл | Назначение | Ключевые имена |
|------|------|------------|----------------|
| 5.1 | `tracing.py` | трассировка запроса сквозь слои, атрибуты GenAI | `Tracer`, `Span`, `Trace`, `set_llm_attributes`, `current_trace_id` |
| 5.2 | `langfuse_export.py` | выгрузка трасс и оценок в Langfuse через Protocol | `LangfuseSink`, `BufferedExporter`, `Score` |
| 5.3 | `latency.py` | TTFT, этапы и хвосты задержки, SLO | `extract_breakdown`, `LatencyStore`, `evaluate_slos` |
| 5.4 | `usage.py` | токены и стоимость по тенантам и функциям, аномалии расхода | `UsageCollector`, `aggregate`, `detect_anomalies` |
| 5.5 | `quality_alerts.py` | алерты на качество, burn rate, контекст версий, дашборд | `QualityRule`, `evaluate_quality`, `AlertManager`, `build_dashboard` |

## `app/hitl/` — неопределённость, эскалация, проверка людьми

| Урок | Файл | Назначение | Ключевые имена |
|------|------|------------|----------------|
| 6.1 | `uncertainty.py` | шесть сигналов неопределённости, решение ответить / уточнить / отказать | `collect_uncertainty`, `decide_answerability`, `AnswerAction` |
| 6.2 | `confidence.py` | confidence, калибровка, кривая автоматизации | `ConfidenceScorer`, `IsotonicCalibrator`, `choose_threshold` |
| 6.3 | `escalation.py` | триггеры эскалации, маршрут, пакет передачи, пульт оператора | `evaluate_escalation`, `build_packet`, `EscalationDesk` |
| 7.1 | `review_queue.py` | очереди проверки: приоритет, SLA, золотые задания | `ReviewQueue`, `ReviewItem`, `ReviewPolicy` |
| 7.2 | `approval.py` | согласование необратимых действий, подпись, аудит | `ApprovalPipeline`, `ApprovalPolicy`, `AuditLog` |
| 7.3 | `response_envelope.py` | конверт ответа: уровень уверенности, источники, оговорки | `build_envelope`, `ResponseEnvelope`, `trust_report` |

## `app/flywheel/` — обратная связь, разметка, цикл улучшения

| Урок | Файл | Назначение | Ключевые имена |
|------|------|------------|----------------|
| 8.1 | `feedback.py` | явная обратная связь: таксономия причин, отзыв привязан к трассе | `build_event`, `FeedbackStore`, `slice_bias` |
| 8.2 | `implicit_signals.py` | неявные сигналы сессии и исход обращения | `SignalExtractor`, `OutcomeScorer`, `evaluate_session` |
| 8.3 | `llm_labeling.py` | LLM-разметка по гайдлайну, ансамбль, согласие с экспертами | `LLMLabeler`, `EnsembleLabeler`, `LabelStore` |
| 8.4 | `auto_labeling.py` | каскад правила -> LLM -> эксперт, отбор для экспертов | `Cascade`, `select_for_experts`, `estimate_auto_accuracy` |
| 9.1 | `corrections.py` | пары «плохой ответ -> исправление», проверка и экспорт | `pairs_from_edits`, `CorrectionVerifier`, `run_pipeline` |
| 9.2 | `drift.py` | дрейф данных: PSI, покрытие кластерами, устаревшие эталоны | `psi`, `cluster_coverage`, `build_drift_report` |
| 9.3 | `loop.py` | цикл улучшения: проблемы, бэклог, кандидаты, эффект | `collect_problems`, `Backlog`, `FlywheelLoop` |

## Как модули связаны

- Версия системы (`SystemVersion`, `cases.py`) — общий ключ: её пишут в трассу (`release_gate.trace_attributes`), в отзыв (`feedback.py`), в журнал выкаток (`ReleaseLog`) и в контекст алерта.
- `trace_id` из `tracing.py` связывает запрос, оценку судьи (`online_eval.py`), отзыв (`feedback.py`), сессию (`implicit_signals.py`) и находку в бэклоге (`loop.py`).
- Метрики пишут `runner.py` (offline) и `online_eval.py` (online) в одном формате `MetricScore`: одни и те же `Scorer` работают на датасете и на трафике.
- Релиз проходит `regression.py` -> `judge_calibration.py` (допуск судьи) -> `hallucination.py` -> `release_gate.py` -> канарейка `ReleaseLog` -> `ab_analysis.py`.
- Уверенность (`uncertainty.py` -> `confidence.py`) решает, что делать с ответом: показать с конвертом (`response_envelope.py`), отправить на проверку (`review_queue.py`) или передать оператору (`escalation.py`). Решения людей возвращаются как метки (`llm_labeling.LabelStore`, `corrections.py`).
- Алерты (`quality_alerts.py`) читают агрегаты `online_eval.py` и журнал `release_gate.ReleaseLog`; проблемы из алертов, отзывов и дрейфа попадают в `loop.py`, а исправление снова проходит `release_gate.py`.

## Порядок выполнения заданий

1. Основа оценки: 1.1 -> 1.2 -> 1.3 (контракты, прогон, метрики).
2. Данные: 2.1 -> 2.2 -> 2.3. Метрики и судьи: 3.1 -> 3.2 -> 3.3 -> 3.4 -> 3.5 (3.3 требует 3.2 и `llm_labeling` 8.3, 3.4 требует 3.2).
3. Релизы и эксперименты: 4.1 -> 4.2 (нужны 1.1, 3.3, 3.4) -> 4.3 -> 4.4.
4. Observability: 5.1 -> 5.2 -> 5.3 -> 5.4 -> 5.5 (5.5 требует 4.2, 4.4, 5.3, 5.4).
5. HITL: 6.1 -> 6.2 -> 6.3 (6.3 требует 6.1, 6.2, 8.3 и граф курса 7), затем 7.1 -> 7.2 -> 7.3.
6. Обратная связь: 8.1 -> 8.2 -> 8.3 -> 8.4 (8.3 нужен `generate_with_contract` курса 6, урок 1.4).
7. Flywheel: 9.1 -> 9.2 -> 9.3 (требует 4.2, 4.4, 8.1, 8.2, 9.2).
8. Финал: 9.4 `quality_platform.py` — требует практически всех заданий выше (см. задание урока 9.4).

Тесты слоя лежат в плоской папке `tests/` с префиксами `test_eval_*`, `test_obs_*`, `test_hitl_*`, `test_flywheel_*`.
Быстрая проверка всего слоя: `pytest tests -q -m unit -k "test_eval_ or test_obs_ or test_hitl_ or test_flywheel_"`.
Релиз курса: `git diff --stat v7.0-agents..v8.0-eval` и тег `v8.0-eval`.
