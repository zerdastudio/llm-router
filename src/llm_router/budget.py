"""A spending allowance per role, over a time window, with reservations for calls in flight."""
from __future__ import annotations

import math
import sys
import time

from .base import BudgetExhausted
from .limits import Clock


class Reservation:
    """The worst-case cost of one call, held against the cap until the call ends."""

    __slots__ = ("amount", "open")

    def __init__(self, amount: float):
        self.amount = amount
        self.open = True


class RoleBudget:
    """`cap_usd` per window of `window_s` seconds (None: one window that never reopens).

    Every call reserves its worst-case cost before it is sent, and is sent only if that fits:
    spent + held by calls in flight + this call's worst case <= cap. When the answer comes back the reservation
    becomes the real cost; when the call fails or is cancelled, the reservation is released.

    So the cap holds under any number of concurrent requests, as long as each worst case is not below the real
    cost. The output side of the worst case is the whole output room at the highest output price: exact, as long
    as the provider counts thinking inside that room. The input side is an estimate from characters, so a provider
    that counts far more input tokens than expected can still take the spending a little past the cap.

    The window starts with the first call reserved in it, or when the previous one ends while calls are still in
    flight (they settle into it), or with a cost charged while no window is running. `spent` is the spending of the
    current window: reading it, or charging a cost, looks at the clock first. No method awaits, so concurrent tasks
    on one event loop cannot interleave inside them.
    """

    def __init__(self, cap_usd: float, window_s: float | None = 86400.0, clock: Clock = time.monotonic):
        if not (isinstance(cap_usd, (int, float)) and not isinstance(cap_usd, bool) and math.isfinite(cap_usd)
                and cap_usd > 0):
            raise ValueError(f"the cap must be a positive number of dollars, not {cap_usd!r}")
        if window_s is not None and not (math.isfinite(window_s) and window_s > 0):
            raise ValueError(f"the window must be a positive number of seconds or None, not {window_s!r}")
        self.cap = float(cap_usd)
        self.window_s = window_s
        self._spent = 0.0
        self.reserved = 0.0
        self._held = 0   # reservations still open: when none is left, `reserved` is exactly zero
        self._start: float | None = None
        self._clock = clock

    def _roll(self) -> None:
        if self.window_s is not None and self._start is not None and self._clock() - self._start >= self.window_s:
            self._spent = 0.0
            # Calls still in flight keep their reservations and settle into the new window: if there are any, that
            # window starts now, so it has an end; if not, it starts with the next call reserved.
            self._start = self._clock() if self._held else None

    @property
    def spent(self) -> float:
        """What the current window has spent: zero once the window that spent it has ended."""
        self._roll()
        return self._spent

    @spent.setter
    def spent(self, value: float) -> None:
        self._roll()
        self._spent = value

    def resets_in(self) -> float | None:
        self._roll()
        if self.window_s is None or self._start is None:
            return None
        return max(self._start + self.window_s - self._clock(), 0.0)

    def is_open(self) -> bool:
        self._roll()
        return self.spent + self.reserved < self.cap

    def reserve(self, role: str, amount: float, attempts: list | None = None, *, free: bool = False) -> Reservation:
        """Hold `amount` for one call, or raise BudgetExhausted if it does not fit. With `free`, nothing is held and
        the call is never refused, even when the cap is full or passed."""
        self._roll()
        if math.isnan(amount):   # it would pass any cap, and `reserved` would stay NaN after it
            raise ValueError("the amount to reserve is not a number")
        amount = 0.0 if free else max(float(amount), 0.0)
        # a sum that fills the cap exactly fits: the tolerance is a billionth of the cap (and no cap becomes endless)
        if not free and self.spent + self.reserved + amount > min(self.cap * (1 + 1e-9), sys.float_info.max):
            raise BudgetExhausted(role, self.spent, self.cap, self.resets_in(), needed=amount,
                                  reserved=self.reserved, attempts=attempts, window_s=self.window_s)
        if self._start is None:
            self._start = self._clock()
        self.reserved += amount
        self._held += 1
        return Reservation(amount)

    def release(self, reservation: Reservation) -> None:
        if reservation.open:
            reservation.open = False
            self._held -= 1
            self.reserved = max(self.reserved - reservation.amount, 0.0) if self._held > 0 else 0.0

    def settle(self, reservation: Reservation, cost: float) -> None:
        """The call came back: free its reservation and charge what it really cost."""
        self.release(reservation)
        self.add(cost)

    def add(self, cost: float) -> None:
        if cost and isinstance(cost, (int, float)) and math.isfinite(cost) and cost > 0:
            self._roll()   # a cost never goes into a window that has ended
            self._spent += cost
            if self._start is None:
                self._start = self._clock()   # a cost with no window running opens one, so it expires in turn
