import functools
import logging
import time
from typing import Any, Callable, TypeVar, cast

# Setup logger matching logging configurations
logger = logging.getLogger("api")

F = TypeVar("F", bound=Callable[..., Any])


class Timer:
    """
    Context manager providing performance logging metrics.
    Useful for latency analytics.
    """
    def __init__(self, description: str = "Code Block") -> None:
        self.description = description
        self.start_time: float = 0.0
        self.latency_ms: float = 0.0

    def __enter__(self) -> "Timer":
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        end_time = time.perf_counter()
        self.latency_ms = (end_time - self.start_time) * 1000.0
        logger.info(
            f"Execution profiling: '{self.description}' completed in {self.latency_ms:.2f} ms"
        )


def timed(func: F) -> F:
    """
    Decorator logging the execution time of wrapped functions.
    """
    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        result = func(*args, **kwargs)
        duration_ms = (time.perf_counter() - start) * 1000.0
        logger.info(
            f"Latency profiling: Function '{func.__name__}' completed in {duration_ms:.2f} ms"
        )
        return result
    return cast(F, wrapper)
