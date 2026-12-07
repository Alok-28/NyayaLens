"""
Per-client hourly rate limit for the expensive endpoints (analysis and refine).

Uses a fixed one-hour window keyed by a SHA-256 hash of the client IP, so no
raw IP is stored. Counts live in Redis when it is connected (shared across
workers) and in process memory otherwise. ``RATE_LIMIT_PER_HOUR=0`` turns
the limit off.
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger("nyayalens.ratelimit")

WINDOW_SECONDS = 3600


@dataclass
class RateDecision:
    allowed: bool
    limit: int
    remaining: int
    retry_after: int  # seconds until the window resets


def client_key(ip: str) -> str:
    return "ratelimit:" + hashlib.sha256(ip.encode()).hexdigest()[:32]


class RateLimiter:
    def __init__(self, limit_per_hour: int, redis_client: Any | None = None) -> None:
        self.limit = limit_per_hour
        self._redis = redis_client
        self._memory: dict[str, tuple[int, float]] = {}  # key → (count, window_start)

    async def hit(self, ip: str, now: float | None = None) -> RateDecision:
        """Record one request from ``ip`` and say whether it is allowed."""
        if self.limit <= 0:
            return RateDecision(True, 0, 0, 0)
        now = time.time() if now is None else now
        key = client_key(ip)

        if self._redis is not None:
            try:
                count = int(await self._redis.incr(key))
                if count == 1:
                    await self._redis.expire(key, WINDOW_SECONDS)
                ttl = int(await self._redis.ttl(key))
                return self._decide(count, ttl if ttl > 0 else WINDOW_SECONDS)
            except Exception as e:  # Redis down mid-flight: fall back to memory
                logger.warning("Rate limit Redis error, using memory: %s", e)

        count, start = self._memory.get(key, (0, now))
        if now - start >= WINDOW_SECONDS:
            count, start = 0, now
        count += 1
        self._memory[key] = (count, start)
        return self._decide(count, int(start + WINDOW_SECONDS - now))

    def _decide(self, count: int, retry_after: int) -> RateDecision:
        return RateDecision(
            allowed=count <= self.limit,
            limit=self.limit,
            remaining=max(self.limit - count, 0),
            retry_after=max(retry_after, 1),
        )


_memory_limiters: dict[int, RateLimiter] = {}


def get_rate_limiter(limit_per_hour: int, redis_client: Any | None) -> RateLimiter:
    """A limiter bound to Redis when available, else one shared in-memory limiter."""
    if redis_client is not None:
        return RateLimiter(limit_per_hour, redis_client)
    if limit_per_hour not in _memory_limiters:
        _memory_limiters[limit_per_hour] = RateLimiter(limit_per_hour)
    return _memory_limiters[limit_per_hour]
