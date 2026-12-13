"""Structured logging helpers safe for both Webots console and headless execution."""

from typing import Optional


class RobotLogger:
    """Lightweight simulation-aware logger without GUI or file side-effect requirements."""

    LEVELS = {"DEBUG": 10, "INFO": 20, "WARN": 30, "ERROR": 40}

    def __init__(self, name: str = "RescueBot", level: str = "INFO") -> None:
        self.name = name
        self._level = self.LEVELS.get(level.upper(), 20)
        self._time_fn = None

    def attach_time_source(self, time_fn) -> None:
        """Attach a callable returning simulation time in seconds."""
        self._time_fn = time_fn

    def set_level(self, level: str) -> None:
        """Update minimum log verbosity level."""
        self._level = self.LEVELS.get(level.upper(), self._level)

    def _emit(self, level_name: str, message: str) -> None:
        if self.LEVELS[level_name] < self._level:
            return
        sim_t: Optional[float] = None
        if self._time_fn is not None:
            try:
                sim_t = float(self._time_fn())
            except Exception:
                sim_t = None
        prefix = f"[{self.name}]" if sim_t is None else f"[{self.name} t={sim_t:6.2f}s]"
        print(f"{prefix} [{level_name}] {message}", flush=True)

    def debug(self, message: str) -> None:
        """Log a debug message."""
        self._emit("DEBUG", message)

    def info(self, message: str) -> None:
        """Log an informational message."""
        self._emit("INFO", message)

    def warn(self, message: str) -> None:
        """Log a warning message."""
        self._emit("WARN", message)

    def error(self, message: str) -> None:
        """Log an error message."""
        self._emit("ERROR", message)
