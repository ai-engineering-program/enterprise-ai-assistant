from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from app.routing.paths import (
    ASYNC_PATH,
    ESCALATION_MARKER,
    ESCALATION_MODEL,
    FAST_PATH,
    FAST_SYSTEM_PROMPT,
    PATH_CONFIGS,
    SLOW_PATH,
    PathDecision,
)


__all__ = [
    "UNVERIFIED_ANSWER",
    "REASON_ESCALATED",
    "Retriever",
    "Generator",
    "Validator",
    "PipelineResult",
    "build_prompt",
    "run_pipeline",
]

UNVERIFIED_ANSWER = "Не удалось подтвердить ответ документами. Уточните вопрос или обратитесь к специалисту."
REASON_ESCALATED = "escalated_from_fast"

Retriever = Callable[[str], Awaitable[list[str]]]            # вопрос -> фрагменты документов
Generator = Callable[[str, str, int], Awaitable[str]]        # (модель, запрос, лимит выходных токенов) -> ответ
Validator = Callable[[str, list[str]], bool]                 # (ответ, фрагменты) -> ответ подтверждён источниками


@dataclass(frozen=True)
class PipelineResult:
    answer: str
    path: str                      # путь, на котором получен итоговый ответ: "fast" или "slow"
    model: str | None              # None — ответ дал шаблон
    retrieval_used: bool
    escalated: bool = False        # быстрый путь не справился, запрос перенаправлен на медленный
    reason: str = ""
    validated: bool | None = None  # None — проверка не выполнялась


def build_prompt(question: str, chunks: list[str], system: str = "") -> str:
    # TODO: собрать запрос к модели из частей, разделённых пустой строкой, в порядке:
    #       system (если не пустая) -> по одному блоку "[Документ N] <фрагмент>" на фрагмент (N с 1) ->
    #       "Вопрос: <question>". Без system и фрагментов получится просто "Вопрос: <question>"
    ...


async def run_pipeline(
    text: str,
    path_decision: PathDecision,
    *,
    retrieve: Retriever,
    generate: Generator,
    validate: Validator | None = None,
) -> PipelineResult:
    # TODO: ASYNC_PATH -> ValueError (асинхронные задачи принимает очередь, а не /query синхронно)
    # TODO: шаблон (path_decision.template не None) -> результат без единого вызова retrieve и generate:
    #       path FAST_PATH, model None, retrieval_used False, reason path_decision.reason
    # TODO: FAST_PATH: НЕ вызывать retrieve; ответ = generate(config.model,
    #       build_prompt(text, [], FAST_SYSTEM_PROMPT), config.max_output_tokens)
    #       Если ответ пустой (после strip) или содержит ESCALATION_MARKER — эскалация: выполнить медленный путь
    #       с конфигурацией dataclasses.replace(PATH_CONFIGS[SLOW_PATH], model=ESCALATION_MODEL),
    #       вернуть его результат с escalated=True и reason=REASON_ESCALATED
    # TODO: SLOW_PATH: фрагменты = (await retrieve(text))[:config.top_k]; ответ = generate(config.model,
    #       build_prompt(text, фрагменты), config.max_output_tokens); при validation == "full" и заданном validate:
    #       если validate(ответ, фрагменты) ложно — вернуть UNVERIFIED_ANSWER с validated=False, иначе validated=True
    # TODO: каждый await retrieve/generate ограничить asyncio.wait_for(..., config.deadline_s), если срок задан;
    #       asyncio.TimeoutError не перехватывать — /query вернёт 504 (так уже устроено)
    ...
