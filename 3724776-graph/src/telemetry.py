from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import RLock
from time import perf_counter
from typing import Any
from uuid import uuid4


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def elapsed_ms(start: float) -> float:
    return round((perf_counter() - start) * 1000, 3)


@dataclass
class RunTelemetry:
    run_id: str = field(default_factory=lambda: uuid4().hex)
    logs: list[dict[str, Any]] = field(default_factory=list)
    notifications: list[dict[str, Any]] = field(default_factory=list)
    security_events: list[dict[str, Any]] = field(default_factory=list)
    call_counts: dict[str, int] = field(default_factory=lambda: {"model": 0, "tool": 0})
    cache_hits: int = 0
    cache_misses: int = 0
    latency_saved_ms: float = 0.0
    limit_message: str = ""
    invocation_started: float = 0.0
    lock: Any = field(default_factory=RLock, repr=False)

    def log(self, event: str, **details: Any) -> None:
        with self.lock:
            self.logs.append({"timestamp": timestamp(), "run_id": self.run_id, "event": event, **details})

    def notify(self, level: str, message: str, **details: Any) -> None:
        with self.lock:
            self.notifications.append({"timestamp": timestamp(), "run_id": self.run_id,
                                       "level": level, "message": message, **details})

    def record_security(self, risk: dict[str, Any], stage: str) -> None:
        with self.lock:
            self.security_events.append({"timestamp": timestamp(), "run_id": self.run_id,
                                         "stage": stage, **risk})
            self.notify("SECURITY_ALERT", "Запрос заблокирован политикой безопасности", stage=stage,
                        intent=risk["intent"])

    def tokens(self) -> dict[str, int]:
        return {key: sum(row.get("tokens", {}).get(key, 0) for row in self.logs)
                for key in ("input_tokens", "output_tokens", "total_tokens")}

    def tools_used(self) -> list[str]:
        return list(dict.fromkeys(row["tool"] for row in self.logs if row["event"] == "tool_call"))


@dataclass(frozen=True)
class CacheEntry:
    content: str
    latency_ms: float
    tools: tuple[str, ...] = ()


@dataclass
class MiddlewareRuntimeState:
    """Общее хранилище наблюдений по запускам и кэша учебных данных."""
    runs: dict[str, RunTelemetry] = field(default_factory=dict)
    cache: dict[tuple[str, str, str], CacheEntry] = field(default_factory=dict)
    lock: Any = field(default_factory=RLock, repr=False)

    def new_run(self) -> RunTelemetry:
        run = RunTelemetry()
        with self.lock:
            self.runs[run.run_id] = run
        return run

    @property
    def notifications(self) -> list[dict[str, Any]]:
        return [event for run in self.runs.values() for event in run.notifications]

    @property
    def logs(self) -> list[dict[str, Any]]:
        return [event for run in self.runs.values() for event in run.logs]

    @property
    def security_events(self) -> list[dict[str, Any]]:
        return [event for run in self.runs.values() for event in run.security_events]

    @property
    def cache_hits(self) -> int:
        return sum(run.cache_hits for run in self.runs.values())

    @property
    def cache_misses(self) -> int:
        return sum(run.cache_misses for run in self.runs.values())

    @property
    def call_counts(self) -> dict[str, dict[str, int]]:
        return {key: run.call_counts.copy() for key, run in self.runs.items()}
