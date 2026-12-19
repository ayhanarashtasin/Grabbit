"""Per-user sliding-window rate limiter for public traffic protection."""

from __future__ import annotations

import math
import time
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass, field

_MINUTE = 60.0
_DAY = 86_400.0


@dataclass
class _UserBucket:
    minute: deque[float] = field(default_factory=deque)
    day: deque[float] = field(default_factory=deque)
    notices: dict[str, float] = field(default_factory=dict)


# ponytail: single-process in-memory sliding window (bounded to `max_tracked_users`, ~84 MB at 50k users).
# Upgrade path: replace with Redis sliding-window/token-bucket counters when scaling horizontally across processes.
class RateLimiter:
    def __init__(
        self,
        per_minute: int = 6,
        per_day: int = 80,
        *,
        max_tracked_users: int = 50_000,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._per_minute = max(0, per_minute)
        self._per_day = max(0, per_day)
        self._max_users = max(1, max_tracked_users)
        self._clock = clock
        self._buckets: OrderedDict[int, _UserBucket] = OrderedDict()

    @property
    def tracked_users(self) -> int:
        return len(self._buckets)

    @property
    def per_day(self) -> int:
        return self._per_day

    def _bucket(self, user_id: int) -> _UserBucket:
        bucket = self._buckets.get(user_id)
        if bucket is None:
            bucket = _UserBucket()
            self._buckets[user_id] = bucket
            while len(self._buckets) > self._max_users:
                self._buckets.popitem(last=False)
        else:
            self._buckets.move_to_end(user_id)
        return bucket

    def _prune(self, bucket: _UserBucket, now: float) -> None:
        if self._per_minute > 0:
            cutoff_m = now - _MINUTE
            while bucket.minute and bucket.minute[0] <= cutoff_m:
                bucket.minute.popleft()
        if self._per_day > 0:
            cutoff_d = now - _DAY
            while bucket.day and bucket.day[0] <= cutoff_d:
                bucket.day.popleft()

    def _daily_retry_after(self, bucket: _UserBucket, now: float, cost: int) -> int:
        if self._per_day <= 0:
            return 0
        needed = min(cost, self._per_day)
        if len(bucket.day) + needed <= self._per_day:
            return 0
        evict_idx = max(0, len(bucket.day) + needed - self._per_day - 1)
        oldest = bucket.day[min(evict_idx, len(bucket.day) - 1)] if bucket.day else now
        return max(1, math.ceil(oldest + _DAY - now))

    def should_notify(self, user_id: int, kind: str, *, cooldown: float = _MINUTE) -> bool:
        """Return True at most once per `cooldown` per `(user_id, kind)` to avoid warning spam."""
        now = self._clock()
        bucket = self._bucket(user_id)
        last = bucket.notices.get(kind)
        if last is not None and (now - last) < cooldown:
            return False
        bucket.notices[kind] = now
        return True

    def check(self, user_id: int, *, cost: int = 1) -> tuple[bool, int]:
        """Consume request tokens for `user_id` if allowed (1 minute-window msg, `cost` daily links).

        Returns `(allowed, retry_after_seconds)`. Rejected calls do not consume tokens.
        """
        if self._per_minute == 0 and self._per_day == 0:
            return True, 0

        cost = max(1, cost)
        now = self._clock()
        bucket = self._bucket(user_id)
        self._prune(bucket, now)

        if self._per_minute > 0 and len(bucket.minute) >= self._per_minute:
            return False, max(1, math.ceil(bucket.minute[0] + _MINUTE - now))

        retry = self._daily_retry_after(bucket, now, cost)
        if retry:
            return False, retry

        if self._per_minute > 0:
            bucket.minute.append(now)
        if self._per_day > 0:
            bucket.day.extend([now] * min(cost, self._per_day))
        return True, 0

    def check_or_defer(self, user_id: int, *, cost: int = 1) -> tuple[bool, bool, int]:
        """Enforce the daily cap strictly; mark bursts over the per-minute pace for queueing.

        Returns `(allowed, in_burst, retry_after_seconds)`.
        """
        if self._per_minute == 0 and self._per_day == 0:
            return True, False, 0

        cost = max(1, cost)
        now = self._clock()
        bucket = self._bucket(user_id)
        self._prune(bucket, now)

        retry = self._daily_retry_after(bucket, now, cost)
        if retry:
            return False, False, retry

        in_burst = self._per_minute > 0 and len(bucket.minute) >= self._per_minute
        minute_retry = max(1, math.ceil(bucket.minute[0] + _MINUTE - now)) if in_burst else 0
        if self._per_minute > 0:
            bucket.minute.append(now)
        if self._per_day > 0:
            bucket.day.extend([now] * min(cost, self._per_day))
        return True, in_burst, minute_retry
