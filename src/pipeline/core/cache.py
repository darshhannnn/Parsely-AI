"""
Caching system for document processing pipeline
"""

import json
import time
from typing import Any, Optional, Dict, Tuple

from .interfaces import ICacheManager
from .logging_utils import get_pipeline_logger
from .config import get_config

try:
    import redis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False


class MemoryCacheManager(ICacheManager):
    """In-memory cache manager with optional per-key TTL expiration."""

    def __init__(self):
        self._cache: Dict[str, Tuple[Any, Optional[float]]] = {}
        self.logger = get_pipeline_logger()

    def get(self, key: str) -> Optional[Any]:
        entry = self._cache.get(key)
        if entry is None:
            return None
        value, expires_at = entry
        if expires_at is not None and time.monotonic() >= expires_at:
            del self._cache[key]
            return None
        return value

    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> None:
        expires_at = (time.monotonic() + ttl) if (ttl is not None and ttl > 0) else None
        self._cache[key] = (value, expires_at)

    def delete(self, key: str) -> None:
        self._cache.pop(key, None)

    def clear(self) -> None:
        self._cache.clear()


class RedisCacheManager(ICacheManager):
    """Redis-based cache manager"""
    
    def __init__(self, redis_url: str):
        if not REDIS_AVAILABLE:
            raise ImportError("Redis client not available. Install with: pip install redis")
            
        self.redis = redis.from_url(redis_url)
        self.logger = get_pipeline_logger()
        
    def get(self, key: str) -> Optional[Any]:
        data = self.redis.get(key)
        if data:
            return json.loads(data)
        return None
        
    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> None:
        data = json.dumps(value)
        self.redis.set(key, data, ex=ttl)
        
    def delete(self, key: str) -> None:
        self.redis.delete(key)
        
    def clear(self) -> None:
        self.redis.flushdb()


def get_cache_manager() -> ICacheManager:
    """Factory function to get the configured cache manager"""
    config = get_config()
    
    if config.database.cache_type == "redis" and REDIS_AVAILABLE:
        try:
            return RedisCacheManager(config.database.redis_url)
        except Exception as e:
            get_pipeline_logger().warning(f"Failed to initialize Redis cache, falling back to memory: {e}")
            
    return MemoryCacheManager()
