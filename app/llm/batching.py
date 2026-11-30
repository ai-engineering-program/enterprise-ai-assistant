from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Sequence

__all__ = [
    "STRATEGY_STATIC", "STRATEGY_DYNAMIC", "STRATEGY_CONTINUOUS", "STRATEGIES",
    "Request", "TimeModel", "ServerConfig", "RequestResult", "SimReport",
    "percentile", "prepare_requests", "simulate_batched", "simulate_continuous", "simulate",
    "build_report", "compare_strategies", "throughput_gain", "format_comparison",
]

STRATEGY_STATIC = "static"
STRATEGY_DYNAMIC = "dynamic"
STRATEGY_CONTINUOUS = "continuous"
STRATEGIES = (STRATEGY_STATIC, STRATEGY_DYNAMIC, STRATEGY_CONTINUOUS)


@dataclass(frozen=True)
class Request:
    id: str
    arrival_s: float
    prompt_tokens: int
    output_tokens: int

    def __post_init__(self) -> None:
        # TODO: ValueError, если id пустой, arrival_s < 0, prompt_tokens < 1 или output_tokens < 1
        ...


@dataclass(frozen=True)
class TimeModel:
    prefill_base_s: float = 0.02
    prefill_s_per_token: float = 0.0005
    decode_base_s: float = 0.025
    decode_s_per_seq: float = 0.001

    def __post_init__(self) -> None:
        # TODO: ValueError, если prefill_base_s, prefill_s_per_token или decode_s_per_seq < 0,
        #       либо decode_base_s <= 0 (шаг decode обязан занимать время, иначе симуляция зациклится)
        ...

    def prefill_time_s(self, tokens: int) -> float:
        # TODO: время одного вызова prefill на `tokens` токенов:
        #       0.0 при tokens == 0, иначе prefill_base_s + prefill_s_per_token * tokens; tokens < 0 -> ValueError
        ...

    def decode_step_s(self, batch_size: int) -> float:
        # TODO: время одного шага decode для batch_size последовательностей:
        #       0.0 при batch_size == 0, иначе decode_base_s + decode_s_per_seq * batch_size; batch_size < 0 -> ValueError
        ...


@dataclass(frozen=True)
class ServerConfig:
    strategy: str
    max_batch_size: int = 8
    max_wait_s: float = 0.0
    prefill_chunk_tokens: int | None = None

    def __post_init__(self) -> None:
        # TODO: ValueError, если strategy не из STRATEGIES, max_batch_size < 1, max_wait_s < 0,
        #       prefill_chunk_tokens задан и < 1, либо задан при strategy != STRATEGY_CONTINUOUS
        ...


@dataclass(frozen=True)
class RequestResult:
    id: str
    arrival_s: float
    start_s: float          # момент, когда сервер взял запрос в работу (начало его prefill)
    first_token_s: float    # момент, когда сгенерирован первый токен
    finish_s: float         # момент, когда клиент получил последний токен
    prompt_tokens: int
    output_tokens: int
    max_token_gap_s: float = 0.0   # наибольший интервал между соседними токенами одного запроса

    @property
    def queue_wait_s(self) -> float:
        # TODO: start_s - arrival_s
        ...

    @property
    def ttft_s(self) -> float:
        # TODO: first_token_s - arrival_s
        ...

    @property
    def latency_s(self) -> float:
        # TODO: finish_s - arrival_s
        ...


@dataclass(frozen=True)
class SimReport:
    strategy: str
    results: tuple[RequestResult, ...]
    makespan_s: float
    throughput_tok_s: float
    ttft_p50_s: float
    ttft_p95_s: float
    latency_p50_s: float
    latency_p95_s: float
    padding_ratio: float
    max_token_gap_s: float = 0.0


def percentile(values: Sequence[float], p: float) -> float:
    # TODO: перцентиль по методу nearest-rank: отсортировать, k = ceil(p * len(values) / 100)
    #       (сначала умножайте, потом делите: p / 100 * n даёт ошибки округления),
    #       вернуть элемент с номером k (нумерация с 1; k не меньше 1).
    #       Пустой values -> ValueError; p вне (0, 100] -> ValueError
    ...


def prepare_requests(requests: Sequence[Request]) -> list[Request]:
    # TODO: пустой список -> ValueError; повторяющиеся id -> ValueError;
    #       вернуть новый список, отсортированный по (arrival_s, id)
    ...


def simulate_batched(
    requests: Sequence[Request], time_model: TimeModel, config: ServerConfig
) -> SimReport:
    # TODO: static и dynamic batching (strategy другой -> ValueError). Сервер обрабатывает один пакет за раз.
    #       Пакеты формируются из очереди строго по порядку prepare_requests. Для очередного пакета:
    #         full_at = arrival_s запроса номер (i + max_batch_size - 1), либо math.inf, если таких запросов нет
    #         dynamic: trigger = min(full_at, arrival_s первого ожидающего + max_wait_s)
    #         static:  trigger = full_at; если inf (остался неполный хвост) — arrival_s последнего запроса
    #         t0 = max(момент освобождения сервера, trigger)  (сервер свободен с t=0)
    #         в пакет входят первые max_batch_size ожидающих запросов с arrival_s <= t0
    #       Время пакета из b запросов: prefill_end = t0 + prefill_time_s(сумма prompt_tokens);
    #         steps = max(output_tokens); step = decode_step_s(b) (размер пакета не уменьшается,
    #         пока не закончит самый длинный: «слоты» закончивших запросов простаивают);
    #         first_token_s = prefill_end + step; finish_s = prefill_end + steps * step — одинаковые для всех
    #         запросов пакета (ответ отдаётся, когда готов весь пакет); start_s = t0;
    #         max_token_gap_s = step, если output_tokens > 1, иначе 0.0
    #       Сервер освобождается в finish_s пакета. decode_slot_steps пакета = b * steps.
    #       Верните build_report(strategy, результаты, суммарные decode_slot_steps)
    ...


def simulate_continuous(
    requests: Sequence[Request], time_model: TimeModel, config: ServerConfig
) -> SimReport:
    # TODO: continuous batching (strategy другой -> ValueError). Цикл по итерациям, t = текущее время.
    #       Если нет ни активных, ни ожидающих запросов — перейти t к arrival_s следующего запроса.
    #       Итерация:
    #         1. все запросы с arrival_s <= t уходят в очередь ожидания (FIFO);
    #         2. из очереди в активные берутся запросы, пока активных < max_batch_size; start_s = t
    #         3. prefill: бюджет = prefill_chunk_tokens (None — без ограничения). По активным в порядке
    #            поступления каждому, у кого остались токены промпта, отдаётся min(осталось, бюджет) токенов
    #         4. декодируют все активные, у которых промпт обработан полностью (включая тех, кто закончил
    #            prefill в эту же итерацию), их число = b
    #         5. dt = prefill_time_s(токенов prefill за итерацию) + decode_step_s(b); t += dt
    #         6. каждый из b получает токен в момент t: первый токен -> first_token_s = t; для следующих
    #            max_token_gap_s = max(…, t - момент прошлого токена); у кого токены закончились,
    #            finish_s = t, он покидает активные
    #       decode_slot_steps = суммарное число (запрос × шаг decode), т.е. сумма b по итерациям.
    #       Верните build_report(STRATEGY_CONTINUOUS, результаты, decode_slot_steps)
    ...


def simulate(requests: Sequence[Request], time_model: TimeModel, config: ServerConfig) -> SimReport:
    # TODO: continuous -> simulate_continuous, иначе simulate_batched
    ...


def build_report(strategy: str, results: Sequence[RequestResult], decode_slot_steps: int) -> SimReport:
    # TODO: собрать SimReport. Пустые results -> ValueError. results в отчёте — кортеж, отсортированный
    #       по (arrival_s, id).
    #       makespan_s = max(finish_s) - min(arrival_s); throughput_tok_s = сумма output_tokens / makespan_s
    #       (0.0, если makespan_s == 0); ttft_* и latency_* — percentile 50 и 95 по ttft_s и latency_s;
    #       padding_ratio = 1 - сумма output_tokens / decode_slot_steps (0.0, если decode_slot_steps == 0):
    #       доля оплаченных слотов decode, в которых нового токена не появилось;
    #       max_token_gap_s = максимум max_token_gap_s по результатам
    ...


def compare_strategies(
    requests: Sequence[Request], time_model: TimeModel, configs: Mapping[str, ServerConfig]
) -> dict[str, SimReport]:
    # TODO: прогнать один и тот же поток через каждую конфигурацию; ключи и порядок как в configs;
    #       пустой configs -> ValueError
    ...


def throughput_gain(reports: Mapping[str, SimReport], baseline: str) -> dict[str, float]:
    # TODO: throughput_tok_s каждого отчёта, делённый на throughput_tok_s отчёта baseline.
    #       baseline нет в reports -> KeyError; throughput базы <= 0 -> ValueError
    ...


def format_comparison(reports: Mapping[str, SimReport]) -> str:
    header = f"{'name':<14}{'tok/s':>9}{'ttft p50':>10}{'ttft p95':>10}{'lat p50':>10}{'lat p95':>10}{'padding':>9}"
    lines = [header]
    for name, r in reports.items():
        lines.append(
            f"{name:<14}{r.throughput_tok_s:>9.1f}{r.ttft_p50_s:>10.2f}{r.ttft_p95_s:>10.2f}"
            f"{r.latency_p50_s:>10.2f}{r.latency_p95_s:>10.2f}{r.padding_ratio:>9.1%}"
        )
    return "\n".join(lines)
