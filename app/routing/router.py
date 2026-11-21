from __future__ import annotations

import logging
from dataclasses import dataclass


__all__ = [
    "DEFAULT_MODEL",
    "SAFE_MODEL",
    "PASSTHROUGH_REASON",
    "ROUTER_ERROR_REASON",
    "RouteRequest",
    "RouteDecision",
    "Router",
    "route_safely",
]

logger = logging.getLogger(__name__)

# Единственная модель, на которую сегодня уходит весь трафик «Навигатора».
DEFAULT_MODEL = "strong-default"

# Модель на случай сбоя самого маршрутизатора (c05 lesson 6.1): своя, дешёвая, с допуском к ПДн.
# Класс запроса при сбое неизвестен, но 70% запросов простые, а «лишнее» отправлять за границу нельзя.
SAFE_MODEL = "small-local"

PASSTHROUGH_REASON = "passthrough"
ROUTER_ERROR_REASON = "router_error"


@dataclass(frozen=True)
class RouteRequest:
    """Что маршрутизатор знает о запросе. Поля будут добавляться в следующих уроках."""

    text: str
    request_id: str = ""
    department: str = ""
    attachments: int = 0   # число вложений (c05 lesson 3.1); без вложений — 0
    user_id: str = ""      # псевдоним сотрудника или интеграции (c05 lesson 3.4); не имя и не табельный номер
    dialog_id: str = ""    # идентификатор диалога (c05 lesson 7.2): единица случайности для экспериментов; без диалога — пустая строка


@dataclass(frozen=True)
class RouteDecision:
    """Решение маршрутизации: куда отправить запрос и почему."""

    model: str
    request_class: str | None = None   # "simple" / "medium" / "complex"; пока всегда None
    tool: str | None = None            # название инструмента; пока всегда None
    fallback_model: str | None = None  # запасная модель; пока всегда None
    reason: str = ""                   # человекочитаемая причина решения, попадает в журнал


class Router:
    """Маршрутизатор запросов. Сейчас — сквозная передача (passthrough): всё идёт на модель по умолчанию."""

    def __init__(self, default_model: str = DEFAULT_MODEL) -> None:
        # TODO: сохранить default_model в self.default_model
        ...

    def route(self, request: RouteRequest) -> RouteDecision:
        # TODO: вернуть RouteDecision с моделью self.default_model и reason=PASSTHROUGH_REASON;
        #       request_class, tool, fallback_model остаются None
        # TODO: не обращаться к сети и не изменять request — маршрутизатор быстрый и без побочных эффектов
        ...


def route_safely(router: Router, request: RouteRequest, safe_model: str | None = None) -> RouteDecision:
    # TODO: вызвать router.route(request) и вернуть результат
    # TODO: при ЛЮБОМ исключении (Exception) не пробрасывать его дальше:
    #       записать logger.exception(...) и вернуть RouteDecision(model=DEFAULT_MODEL,
    #       reason=ROUTER_ERROR_REASON) — сломанный маршрутизатор не должен ронять /query
    # TODO (c05 lesson 6.1): параметр safe_model. None — поведение выше (strong-default, reason=ROUTER_ERROR_REASON),
    #       чтобы не менять тесты урока 1.4. Задан (например, SAFE_MODEL) — модель решения = safe_model, а
    #       reason = ROUTER_ERROR_REASON + ";safe_model:" + safe_model. В приложении (app/api/routes.py) передавайте
    #       SAFE_MODEL: самый дорогой путь и отправка ПДн за границу при поломке маршрутизатора недопустимы
    ...
