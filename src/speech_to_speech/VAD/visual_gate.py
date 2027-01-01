"""Thread-safe hook for a future camera or pose-engagement sidecar."""

from __future__ import annotations

from threading import Lock


class VisualEngagementGate:
    """A timestamp-free engagement flag that a sidecar can update safely."""

    def __init__(self, initially_engaged: bool = True) -> None:
        self._lock = Lock()
        self._engaged = initially_engaged

    def set_engaged(self, engaged: bool) -> None:
        with self._lock:
            self._engaged = bool(engaged)

    def is_engaged(self) -> bool:
        with self._lock:
            return self._engaged


class AlwaysEngagedGate:
    """Default gate used when the application has no visual input."""

    def is_engaged(self) -> bool:
        return True
