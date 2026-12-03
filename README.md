# Enterprise AI Assistant

Система AI-ассистента, будет построена постепенно в течение 11 курсов программы AI Engineering for Production.

## Прогресс обучения

| Курс | Что добавляется | Git тег |
|------|-----------------|---------|
| [1 — Архитектура ИИ-систем](https://stepik.org/a/288745) | Скелет приложения FastAPI | `c01-*` |
| [2 — Системы RAG](https://stepik.org/a/290247) | Слой RAG (`app/rag/`) | `c02-*` |
| [3 — Поглощение данных](https://stepik.org/a/297067) | Конвейер поглощения (`app/ingestion/`) | `c03-*` |
| [4 — Инженерия контекста](https://stepik.org/a/290650) | Движок контекста (`app/context/`) | `c04-*` |
| [5 — AI маршрутизация](https://stepik.org/a/307543) | Слой маршрутизации (`app/routing/`) | `c05-*` |
| [6 — Структурированный вывод + Экономика](https://stepik.org/a/308859) | Слой structured output (`app/structured/`), кеш (`app/cache/`), экономика (`app/economics/`) | `c06-*` |
| 7 — Агенты и рабочие процессы | Слой агентов и workflow (`app/agents/`): агентный цикл, инструменты, LangGraph, память, multi-agent, guard-ы, оркестрация | `c07-*` |
| 8 — Оценка LLM и LLMOps | Слой качества: оценка и релизы (`app/evaluation/`), observability (`app/observability/`), human-in-the-loop (`app/hitl/`), data flywheel (`app/flywheel/`) | `c08-*` |
| 9 — Надёжность LLM-систем | Слой надёжности (`app/reliability/`): дедлайны, ретраи, circuit breaker, bulkheads, лестница деградации, admission control, chaos-тесты, итоговый стек; локальный inference (`app/llm/`): Ollama, llama.cpp, vLLM, batching, KV cache, квантование | `c09-*` |
| 10 — Деплой LLM в production | Слой Deployment + Scaling (`app/scaling/`): сигналы насыщения, очереди и fair scheduling, GPU/CPU-роутер, балансировщик с prefix affinity, autoscaling с warm pool, spillover в облако, canary-выкатка, итоговая платформа «пиковый день»; образ и манифест (`deploy/`), runbooks (`docs/runbooks/`) | `c10-*` |
| 11 — Финальный проект | Слой Production (`app/production/`): стенд системы, инвентарь и контракты слоёв, composition root, сквозной путь запроса, failure injection и game day, debugging по трейсам и replay, оптимизация и экономика, governance и контролируемая feedback-петля, ревью готовности и неделя запуска; ADR (`docs/adr/`), шаблон postmortem (`docs/postmortems/`) | `c11-*`, `v11.0-production` |

## Структура репозитория

```
app/
├── main.py          ← Точка входа FastAPI (Курс 1)
├── api/             ← Слой API — обработка запросов (Курс 1)
├── routing/         ← Слой маршрутизации ИИ — модель, стоимость, задержка, сбои (Курс 5; карта модулей — app/routing/README.md)
├── structured/      ← Structured output — контракты, генерация JSON, валидация, retry/repair, tiering (Курс 6; карта модулей курса — app/structured/README.md)
├── rag/             ← Слой RAG — генерация с дополнением из базы знаний (Курс 2)
├── ingestion/       ← Конвейер ingestion — обработка документов (Курс 3)
├── context/         ← Движок контекста — сжатие и память (Курс 4)
├── agents/          ← Агенты и workflow — цикл, инструменты, LangGraph, память, multi-agent, guard-ы, саги (Курс 7; карта модулей курса — app/agents/README.md)
├── evaluation/      ← Оценка и релизы — eval-кейсы, датасеты, метрики, LLM-судья, регрессия в CI, release gate, A/B, online-оценка (Курс 8; карта модулей курса — app/evaluation/README.md)
├── hitl/            ← Human-in-the-loop — неопределённость, confidence, эскалация, очереди проверки, approval, конверт ответа (Курс 8)
├── flywheel/        ← Data flywheel — обратная связь, неявные сигналы, LLM-разметка, исправления, дрейф, цикл улучшения (Курс 8)
├── reliability/     ← Надёжность — дедлайны, ретраи, circuit breaker, bulkheads, деградация, admission control, SLO, chaos, итоговый стек (Курс 9; карта модулей курса — app/reliability/README.md)
├── cache/           ← Кеш — prompt caching, кеш ответов, семантический кеш, инвалидация (Курс 6)
├── economics/       ← Экономика — токенные бюджеты, учёт токенов, экономика кеша, batch, ROI (Курс 6)
├── observability/   ← Трассировка, экспорт в Langfuse, задержка, токены и стоимость, алерты на качество (Курс 8)
├── llm/             ← Inference-бэкенды — OpenAI-совместимый клиент, Ollama, llama.cpp, vLLM, реестр, batching, KV cache, квантование и eval-гейт (Курс 9)
├── scaling/         ← Deployment + Scaling — сигналы, очереди, роутер железа, балансировщик, autoscaling, spillover, выкатка, итоговая платформа (Курс 10; карта модулей курса — app/scaling/README.md)
├── production/      ← Финальный проект — сборка слоёв курсов 1–10 в одну систему: стенд, контракты, конвейер, failure injection, debugging, оптимизация, экономика, governance, readiness и неделя запуска (Курс 11; карта модулей курса — app/production/README.md)
└── core/            ← Общие утилиты, конфигурация, базовые классы (Курс 1)
tests/
deploy/              ← Образ inference-реплики и манифест Kubernetes (Курс 10)
docs/runbooks/       ← Runbooks: всплеск трафика на GPU, backlog очереди (Курс 10)
docs/adr/            ← Архитектурные решения (ADR) финального проекта (Курс 11)
docs/postmortems/    ← Шаблон blameless postmortem (Курс 11)
requirements.txt
```

## Быстрый старт (Курс 1)

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
# Открыть http://localhost:8000/health
```
