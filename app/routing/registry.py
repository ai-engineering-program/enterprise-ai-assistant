from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping

from app.routing.cost import ModelPrice, UnknownModelError, prices_from_dict


__all__ = [
    "DEFAULT_REGISTRY_PATH",
    "TIERS",
    "HOSTINGS",
    "RESIDENCIES",
    "RegistryError",
    "LatencyParams",
    "ModelSpec",
    "ModelRegistry",
    "registry_from_dict",
    "load_registry",
]

DEFAULT_REGISTRY_PATH = Path(__file__).with_name("models.yaml")

TIERS = ("small", "mid", "frontier")                         # по возрастанию возможностей
HOSTINGS = ("on_premises", "domestic_cloud", "foreign_cloud")
RESIDENCIES = ("russia", "foreign")
MIN_CAPABILITY = 1
MAX_CAPABILITY = 3


class RegistryError(ValueError):
    """Реестр моделей составлен неверно. Сообщение называет модель и поле."""


@dataclass(frozen=True)
class LatencyParams:
    """Параметры задержки из урока 1.3: T = сеть + очередь + TTFT + выход / скорость."""

    network_s: float
    queue_s: float
    ttft_base_s: float
    ttft_per_1k_input_s: float   # прибавка к TTFT на каждые 1 000 входных токенов
    tokens_per_s: float          # скорость генерации

    def expected_seconds(self, input_tokens: int, output_tokens: int) -> float:
        # TODO: network_s + queue_s + (ttft_base_s + ttft_per_1k_input_s * input_tokens / 1000)
        #       + output_tokens / tokens_per_s
        ...


@dataclass(frozen=True)
class ModelSpec:
    """Паспорт одной модели. Хранит факты; решения «куда отправить запрос» принимает маршрутизатор."""

    name: str
    tier: str                        # из TIERS
    capability: int                  # 1..3: какие классы запросов модель держит
    hosting: str                     # из HOSTINGS
    data_residency: str              # из RESIDENCIES
    personal_data_allowed: bool      # можно ли отправлять персональные данные (152-ФЗ)
    context_window: int              # вход + выход, токенов
    max_output_tokens: int
    chars_per_token: float           # символов русского текста на токен
    price: ModelPrice
    latency: LatencyParams
    max_concurrent: int              # квота одновременных запросов
    currency_exposure: str | None = None   # "USD" и т. п.; None — цена в рублях без привязки к курсу

    def estimate_tokens(self, chars: int) -> int:
        # TODO: chars / chars_per_token с округлением ВВЕРХ; 0 символов -> 0 токенов;
        #       любой ненулевой текст -> не меньше 1 токена; отрицательные chars -> ValueError
        ...

    def fits(self, input_tokens: int, output_tokens: int = 0) -> bool:
        # TODO: True, если input_tokens + output_tokens <= context_window
        #       И output_tokens <= max_output_tokens
        ...


class ModelRegistry:
    """Неизменяемый набор ModelSpec. Порядок моделей — как в файле."""

    def __init__(self, models: Mapping[str, ModelSpec], prices_as_of: str) -> None:
        # TODO: сохранить КОПИЮ словаря моделей (dict(models)) и дату цен в self.prices_as_of
        ...

    def __contains__(self, name: object) -> bool:
        # TODO
        ...

    def __len__(self) -> int:
        # TODO
        ...

    def __iter__(self) -> Iterator[ModelSpec]:
        # TODO: перебирать ModelSpec в порядке файла
        ...

    def names(self) -> list[str]:
        # TODO: имена моделей в порядке файла
        ...

    def get(self, name: str) -> ModelSpec:
        # TODO: нет такой модели -> UnknownModelError(name) (класс из cost.py)
        ...

    def prices(self) -> dict[str, ModelPrice]:
        # TODO: вернуть НОВЫЙ словарь {имя: ModelPrice} — его принимает CostCalculator
        ...

    def chars_per_token(self) -> dict[str, float]:
        # TODO: {имя: chars_per_token} — замена жёсткой таблицы CHARS_PER_TOKEN из cost_breakdown.py
        ...

    def candidates(
        self,
        *,
        min_capability: int = MIN_CAPABILITY,
        personal_data: bool = False,
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> list[ModelSpec]:
        # TODO: оставить модели, у которых capability >= min_capability;
        #       при personal_data=True — только personal_data_allowed;
        #       только те, куда запрос помещается (fits(input_tokens, output_tokens))
        # TODO: порядок — по возрастанию capability, затем по input_per_mtok, затем по имени:
        #       самая слабая достаточная модель первой. Реестр цену за токен не «оптимизирует»
        ...


def _parse_latency(model: str, raw: Any) -> LatencyParams:
    # TODO: raw — словарь ровно с 5 ключами LatencyParams; лишний или пропавший ключ -> RegistryError
    #       с именем модели; числа неотрицательные, tokens_per_s > 0 (bool числом не считается)
    ...


def _parse_model(name: str, raw: Any) -> ModelSpec:
    # TODO: проверить поля одной модели и собрать ModelSpec (правила — в описании задания)
    # TODO: цену строить через prices_from_dict({name: raw["price"]}); его ValueError оборачивать
    #       в RegistryError с именем модели
    ...


def registry_from_dict(raw: Mapping[str, Any]) -> ModelRegistry:
    # TODO: верхний уровень — только ключи version (необязателен), prices_as_of (обязателен), models
    # TODO: models — непустой словарь; prices_as_of — строка или datetime.date (хранить как ISO-строку)
    # TODO: любая ошибка формата -> RegistryError, а не KeyError/TypeError/AttributeError
    ...


def load_registry(path: str | Path = DEFAULT_REGISTRY_PATH) -> ModelRegistry:
    # TODO: прочитать YAML (import yaml внутри функции; yaml.safe_load, файл в UTF-8)
    # TODO: пустой файл или не словарь на верхнем уровне -> RegistryError
    # TODO: вернуть registry_from_dict(...)
    ...
