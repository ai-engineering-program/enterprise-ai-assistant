from __future__ import annotations

import operator
from dataclasses import dataclass, field
from typing import Annotated, Any, Mapping, Protocol, Sequence, TypedDict

from langgraph.graph import END, START, StateGraph

from app.rag.retriever import RetrievedChunk
from app.routing.classifier import UNKNOWN_INTENT
from app.structured.contract import (
    ContractValidationError,
    GenerationRequest,
    LLMClient,
    ParseError,
)

__all__ = [
    "NODE_CLASSIFY",
    "NODE_GENERATE",
    "NODE_CHECK",
    "NODE_ESCALATE",
    "RETRIEVE_PREFIX",
    "OUTCOME_ANSWERED",
    "OUTCOME_ESCALATED",
    "REASON_INTENT",
    "REASON_CHECK_FAILED",
    "ROUTE_DONE",
    "ROUTE_ESCALATE",
    "DEFAULT_ESCALATE_INTENTS",
    "DEFAULT_ESCALATION_MESSAGE",
    "Retriever",
    "IntentPredictor",
    "AnswerContract",
    "SupportConfig",
    "SupportDeps",
    "SupportState",
    "merge_chunks",
    "retrieve_node_name",
    "build_answer_prompt",
    "answer_text",
    "classify_node",
    "retrieve_node",
    "generate_node",
    "check_node",
    "escalate_node",
    "route_after_classify",
    "route_after_check",
    "build_support_builder",
    "build_support_graph",
    "run_support",
]

# --------------------------------------------------------------------------
# Имена узлов, исходы и метки маршрутов (готово, не менять).
# На них опираются тесты и расширения следующих уроков (3.2 — цикл и guard, 3.3 — checkpointing).
# --------------------------------------------------------------------------

NODE_CLASSIFY = "classify"
NODE_GENERATE = "generate"
NODE_CHECK = "check"
NODE_ESCALATE = "escalate"
RETRIEVE_PREFIX = "retrieve_"

OUTCOME_ANSWERED = "answered"
OUTCOME_ESCALATED = "escalated"

REASON_INTENT = "intent"              # намерение требует человека (или классификатор не уверен)
REASON_CHECK_FAILED = "check_failed"  # ответ не прошёл проверку по контракту

# Метки, которые возвращают функции маршрутизации. Имена узлов от них отделены:
# структура графа меняется, а функции маршрутов остаются прежними.
ROUTE_DONE = "done"
ROUTE_ESCALATE = "escalate"

DEFAULT_ESCALATE_INTENTS = frozenset({UNKNOWN_INTENT, "legal", "complaint"})
DEFAULT_ESCALATION_MESSAGE = "Передаю обращение специалисту поддержки: он ответит вам в ближайшее время."


# --------------------------------------------------------------------------
# Зависимости графа (готово, не менять)
# --------------------------------------------------------------------------


class Retriever(Protocol):
    """Подходит RAGRetriever из app/rag/retriever.py и любой объект с таким методом."""

    def retrieve(self, query: str, top_k: int = 3) -> Sequence[RetrievedChunk]: ...


class IntentPredictor(Protocol):
    """Подходит EmbeddingClassifier из app/routing/classifier.py: predict(text) -> Prediction."""

    def predict(self, text: str) -> Any: ...


class AnswerContract(Protocol):
    """То, что граф берёт у OutputContract курса 6 (утиная типизация, как ContractLike в workflows.py)."""

    @property
    def contract_id(self) -> str: ...

    def parse(self, raw_text: str) -> Any: ...

    def validate(self, data: Any) -> Any: ...


@dataclass(frozen=True)
class SupportConfig:
    top_k: int = 3
    escalate_intents: frozenset[str] = DEFAULT_ESCALATE_INTENTS
    escalation_message: str = DEFAULT_ESCALATION_MESSAGE
    contract_name: str = "support_answer"
    contract_version: str = "1"
    model: str | None = None


@dataclass(frozen=True)
class SupportDeps:
    """Всё, что нужно узлам снаружи. Граф не создаёт клиентов сам: тест подставляет fake."""

    classifier: IntentPredictor
    retrievers: Mapping[str, Retriever]
    llm: LLMClient
    contract: AnswerContract
    config: SupportConfig = field(default_factory=SupportConfig)


# --------------------------------------------------------------------------
# Состояние графа и reducer — ВАШЕ ЗАДАНИЕ (reducer)
# --------------------------------------------------------------------------


def merge_chunks(left: list[RetrievedChunk], right: list[RetrievedChunk]) -> list[RetrievedChunk]:
    # TODO: объединить два списка в один, не меняя входные списки
    # TODO: дубликаты (одинаковые source и text) оставить один раз
    # TODO: результат отсортировать по score по убыванию, при равенстве — по (source, text):
    #       порядок прихода веток не должен влиять на итог (reducer коммутативен)
    ...


class SupportState(TypedDict, total=False):
    # вход
    question: str
    # результаты узлов (перезаписываются: одно значение, пишет один узел)
    intent: str
    draft: str
    check_ok: bool
    check_errors: list[str]
    answer: str
    outcome: str
    escalation_reason: str
    # накапливаемые поля (пишут параллельные ветки или несколько узлов) — нужен reducer
    chunks: Annotated[list[RetrievedChunk], merge_chunks]
    trace: Annotated[list[str], operator.add]
    errors: Annotated[list[str], operator.add]
    llm_calls: Annotated[int, operator.add]
    input_tokens: Annotated[int, operator.add]
    output_tokens: Annotated[int, operator.add]


# --------------------------------------------------------------------------
# Готовые вспомогательные функции (готово, не менять)
# --------------------------------------------------------------------------


def retrieve_node_name(source: str) -> str:
    return f"{RETRIEVE_PREFIX}{source}"


def build_answer_prompt(question: str, chunks: Sequence[RetrievedChunk]) -> str:
    if chunks:
        context = "\n\n".join(f"[Документ {i}] ({c.source})\n{c.text}" for i, c in enumerate(chunks, start=1))
    else:
        context = "(релевантных документов не найдено)"
    return (
        "Ответь клиенту поддержки по документам. Верни JSON "
        '{"answer": "<текст>", "sources": ["<источник>", ...]}.\n\n'
        f"Документы:\n{context}\n\nВопрос: {question}"
    )


def answer_text(value: Any) -> str:
    """Текст ответа из объекта, который вернул contract.validate: dict или модель с полем answer."""
    if isinstance(value, Mapping):
        return str(value["answer"])
    return str(value.answer)


# --------------------------------------------------------------------------
# Узлы — ВАШЕ ЗАДАНИЕ. Узел: (state, зависимости) -> только ИЗМЕНЕНИЯ состояния.
# --------------------------------------------------------------------------


def classify_node(state: SupportState, deps: SupportDeps) -> dict[str, Any]:
    # TODO: label = deps.classifier.predict(state["question"]).intent
    # TODO: любое исключение классификатора или пустая метка (None, "") -> UNKNOWN_INTENT
    # TODO: вернуть ТОЛЬКО изменения: {"intent": ..., "trace": [NODE_CLASSIFY]}; state не менять
    ...


def retrieve_node(state: SupportState, source: str, retriever: Retriever, config: SupportConfig) -> dict[str, Any]:
    # TODO: name = retrieve_node_name(source); retriever.retrieve(state["question"], top_k=config.top_k)
    # TODO: успех -> {"chunks": list(найденное), "trace": [name]}
    # TODO: исключение -> деградация, а не падение графа:
    #       {"errors": [f"{name}: {ТипИсключения}: {сообщение}"], "trace": [name]} (ключа "chunks" нет)
    ...


def generate_node(state: SupportState, deps: SupportDeps) -> dict[str, Any]:
    # TODO: prompt = build_answer_prompt(вопрос, state.get("chunks", []))
    # TODO: deps.llm.complete(GenerationRequest(prompt=..., contract_name=config.contract_name,
    #       contract_version=config.contract_version, model=config.model))
    # TODO: вернуть {"draft": текст, "llm_calls": 1, "input_tokens": ..., "output_tokens": ...,
    #       "trace": [NODE_GENERATE]} — счётчики это приращения, их суммирует reducer
    ...


def check_node(state: SupportState, deps: SupportDeps) -> dict[str, Any]:
    # TODO: value = deps.contract.validate(deps.contract.parse(state.get("draft", "")))
    # TODO: ParseError -> {"check_ok": False, "check_errors": [str(exc)], "trace": [NODE_CHECK]}
    # TODO: ContractValidationError -> то же, но check_errors = list(exc.errors) или [str(exc)], если список пуст
    # TODO: успех -> {"check_ok": True, "check_errors": [], "answer": answer_text(value),
    #       "outcome": OUTCOME_ANSWERED, "trace": [NODE_CHECK]}
    # TODO: другие исключения не перехватывать: это баг контракта, а не плохой ответ модели
    ...


def escalate_node(state: SupportState, deps: SupportDeps) -> dict[str, Any]:
    # TODO: причина: REASON_CHECK_FAILED, если state.get("check_ok") is False, иначе REASON_INTENT
    # TODO: вернуть {"answer": deps.config.escalation_message, "outcome": OUTCOME_ESCALATED,
    #       "escalation_reason": <причина>, "trace": [NODE_ESCALATE]}
    ...


# --------------------------------------------------------------------------
# Функции маршрутизации — ВАШЕ ЗАДАНИЕ. Они только читают состояние и возвращают метку.
# --------------------------------------------------------------------------


def route_after_classify(state: SupportState, deps: SupportDeps) -> list[str]:
    # TODO: намерение (state.get("intent", UNKNOWN_INTENT)) входит в deps.config.escalate_intents ->
    #       вернуть [NODE_ESCALATE]
    # TODO: иначе — список имён узлов retrieve для ВСЕХ источников из deps.retrievers
    #       (через retrieve_node_name, в порядке словаря): LangGraph запустит их параллельно
    # TODO: функция только читает состояние и ничего не изменяет
    ...


def route_after_check(state: SupportState) -> str:
    # TODO: check_ok истинно -> ROUTE_DONE, иначе (в том числе поля нет) -> ROUTE_ESCALATE
    ...


# --------------------------------------------------------------------------
# Сборка графа — ВАШЕ ЗАДАНИЕ
# --------------------------------------------------------------------------


def build_support_builder(deps: SupportDeps) -> StateGraph:
    # TODO: deps.retrievers пуст -> ValueError
    # TODO: builder = StateGraph(SupportState)
    # TODO: узлы: NODE_CLASSIFY, по одному узлу retrieve_node_name(source) на каждый источник,
    #       NODE_GENERATE, NODE_CHECK, NODE_ESCALATE. Зависимости — через замыкание:
    #       lambda state: classify_node(state, deps). В цикле по источникам привяжите source и retriever
    #       аргументами по умолчанию (lambda state, source=source, retriever=retriever: ...)
    # TODO: рёбра: START -> NODE_CLASSIFY; условное ребро из NODE_CLASSIFY через route_after_classify
    #       (path_map — список [NODE_ESCALATE, *имена retrieve]); все узлы retrieve -> NODE_GENERATE
    #       одним вызовом add_edge(<список имён>, NODE_GENERATE) — это join: generate ждёт все ветки;
    #       NODE_GENERATE -> NODE_CHECK; условное ребро из NODE_CHECK через route_after_check
    #       с path_map {ROUTE_DONE: END, ROUTE_ESCALATE: NODE_ESCALATE}; NODE_ESCALATE -> END
    # TODO: вернуть builder НЕ скомпилированным: следующие уроки добавят узлы до compile()
    ...


def build_support_graph(deps: SupportDeps, *, checkpointer: Any = None, name: str = "support_graph"):
    # TODO: build_support_builder(deps).compile(checkpointer=checkpointer, name=name)
    ...


# --------------------------------------------------------------------------
# Запуск (готово, не менять)
# --------------------------------------------------------------------------


def run_support(graph: Any, question: str, *, config: Mapping[str, Any] | None = None) -> SupportState:
    """Один прогон графа: вход — вопрос, выход — итоговое состояние."""
    return graph.invoke({"question": question}, config=dict(config) if config else None)
