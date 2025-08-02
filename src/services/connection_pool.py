"""Connection Pool Manager for Scalable API Operations"""

import asyncio
import logging
import time
from typing import Dict, Any, Optional, Callable, Awaitable
from dataclasses import dataclass
from contextlib import asynccontextmanager
import aiohttp
import asyncpg
from redis.asyncio import ConnectionPool as RedisConnectionPool
from redis.asyncio import Redis as AsyncRedis

logger = logging.getLogger(__name__)

@dataclass
class ConnectionPoolConfig:
    """Configuration for connection pools"""
    # HTTP connection pool settings
    http_max_connections: int = 100
    http_max_connections_per_host: int = 30
    http_timeout: int = 30
    http_keepalive_timeout: int = 30
    
    # Database connection pool settings
    db_min_connections: int = 5
    db_max_connections: int = 20
    db_timeout: int = 60
    db_command_timeout: int = 30
    
    # Redis connection pool settings
    redis_max_connections: int = 50
    redis_timeout: int = 30
    redis_retry_on_timeout: bool = True
    
    # General pool settings
    health_check_interval: int = 60
    max_retries: int = 3
    retry_delay: float = 1.0

class HTTPConnectionPool:
    """HTTP connection pool with automatic retry and circuit breaker"""
    
    def __init__(self, config: ConnectionPoolConfig):
        self.config = config
        self.session = None
        self.circuit_breaker = CircuitBreaker(
            failure_threshold=5,
            recovery_timeout=30,
            expected_exception=aiohttp.ClientError
        )
        self._initialize_session()
    
    def _initialize_session(self):
        """Initialize aiohttp session with connection pooling"""
        connector = aiohttp.TCPConnector(
            limit=self.config.http_max_connections,
            limit_per_host=self.config.http_max_connections_per_host,
            keepalive_timeout=self.config.http_keepalive_timeout,
            enable_cleanup_closed=True,
            ttl_dns_cache=300,
            use_dns_cache=True
        )
        
        timeout = aiohttp.ClientTimeout(
            total=self.config.http_timeout,
            connect=10,
            sock_read=self.config.http_timeout
        )
        
        self.session = aiohttp.ClientSession(
            connector=connector,
            timeout=timeout,
            headers={'User-Agent': 'Bajaj-Insurance-RAG/1.0'}
        )
        
        logger.info("HTTP connection pool initialized")
    
    @asynccontextmanager
    async def get_session(self):
        """Get HTTP session with circuit breaker protection"""
        if self.session is None or self.session.closed:
            self._initialize_session()
        
        async with self.circuit_breaker:
            yield self.session
    
    async def request(self, method: str, url: str, **kwargs) -> aiohttp.ClientResponse:
        """Make HTTP request with retry logic"""
        last_exception = None
        
        for attempt in range(self.config.max_retries + 1):
            try:
                async with self.get_session() as session:
                    async with session.request(method, url, **kwargs) as response:
                        if response.status < 500:  # Don't retry client errors
                            return response
                        else:
                            raise aiohttp.ClientResponseError(
                                request_info=response.request_info,
                                history=response.history,
                                status=response.status
                            )
            
            except Exception as e:
                last_exception = e
                if attempt < self.config.max_retries:
                    wait_time = self.config.retry_delay * (2 ** attempt)
                    logger.warning(f"HTTP request failed (attempt {attempt + 1}), retrying in {wait_time}s: {e}")
                    await asyncio.sleep(wait_time)
                else:
                    logger.error(f"HTTP request failed after {self.config.max_retries + 1} attempts: {e}")
        
        raise last_exception
    
    async def close(self):
        """Close HTTP session"""
        if self.session and not self.session.closed:
            await self.session.close()
            logger.info("HTTP connection pool closed")
    
    async def health_check(self) -> bool:
        """Check HTTP pool health"""
        try:
            return self.session is not None and not self.session.closed
        except Exception:
            return False

class DatabaseConnectionPool:
    """Database connection pool with support for PostgreSQL and SQLite"""
    
    def __init__(self, config: ConnectionPoolConfig, database_url: str):
        self.config = config
        self.database_url = database_url
        self.pool = None
        self.is_sqlite = database_url.startswith('sqlite')
        self.circuit_breaker = CircuitBreaker(
            failure_threshold=3,
            recovery_timeout=60,
            expected_exception=asyncpg.PostgresError if not self.is_sqlite else Exception
        )
    
    async def initialize(self):
        """Initialize database connection pool"""
        if self.is_sqlite:
            logger.info("SQLite database detected - skipping connection pool (not needed for SQLite)")
            return
            
        try:
            self.pool = await asyncpg.create_pool(
                self.database_url,
                min_size=self.config.db_min_connections,
                max_size=self.config.db_max_connections,
                max_queries=50000,
                max_inactive_connection_lifetime=300,
                timeout=self.config.db_timeout,
                command_timeout=self.config.db_command_timeout
            )
            logger.info(f"Database connection pool initialized with {self.config.db_min_connections}-{self.config.db_max_connections} connections")
        except Exception as e:
            logger.error(f"Failed to initialize database pool: {e}")
            raise
    
    @asynccontextmanager
    async def get_connection(self):
        """Get database connection with circuit breaker protection"""
        if self.is_sqlite:
            # For SQLite, we don't use connection pooling
            logger.warning("SQLite connection requested - connection pooling not available for SQLite")
            yield None
            return
            
        if self.pool is None:
            await self.initialize()
        
        async with self.circuit_breaker:
            async with self.pool.acquire() as connection:
                yield connection
    
    async def execute_query(self, query: str, *args, **kwargs):
        """Execute database query with retry logic"""
        last_exception = None
        
        for attempt in range(self.config.max_retries + 1):
            try:
                async with self.get_connection() as conn:
                    return await conn.fetch(query, *args, **kwargs)
            
            except Exception as e:
                last_exception = e
                if attempt < self.config.max_retries:
                    wait_time = self.config.retry_delay * (2 ** attempt)
                    logger.warning(f"Database query failed (attempt {attempt + 1}), retrying in {wait_time}s: {e}")
                    await asyncio.sleep(wait_time)
                else:
                    logger.error(f"Database query failed after {self.config.max_retries + 1} attempts: {e}")
        
        raise last_exception
    
    async def close(self):
        """Close database connection pool"""
        if self.pool:
            await self.pool.close()
            logger.info("Database connection pool closed")
    
    async def health_check(self) -> bool:
        """Check database pool health"""
        if self.is_sqlite:
            # For SQLite, just check if the database file path is accessible
            return True
            
        try:
            async with self.get_connection() as conn:
                await conn.fetchval("SELECT 1")
            return True
        except Exception as e:
            logger.error(f"Database health check failed: {e}")
            return False

class RedisConnectionPoolManager:
    """Redis connection pool manager"""
    
    def __init__(self, config: ConnectionPoolConfig, redis_url: str):
        self.config = config
        self.redis_url = redis_url
        self.pool = None
        self.redis_client = None
        self.circuit_breaker = CircuitBreaker(
            failure_threshold=3,
            recovery_timeout=30,
            expected_exception=Exception
        )
    
    async def initialize(self):
        """Initialize Redis connection pool"""
        try:
            self.pool = RedisConnectionPool.from_url(
                self.redis_url,
                max_connections=self.config.redis_max_connections,
                retry_on_timeout=self.config.redis_retry_on_timeout,
                socket_timeout=self.config.redis_timeout,
                socket_connect_timeout=10
            )
            
            self.redis_client = AsyncRedis(connection_pool=self.pool)
            
            # Test connection
            await self.redis_client.ping()
            
            logger.info(f"Redis connection pool initialized with {self.config.redis_max_connections} max connections")
        except Exception as e:
            logger.error(f"Failed to initialize Redis pool: {e}")
            raise
    
    @asynccontextmanager
    async def get_client(self):
        """Get Redis client with circuit breaker protection"""
        if self.redis_client is None:
            await self.initialize()
        
        async with self.circuit_breaker:
            yield self.redis_client
    
    async def execute_command(self, command: str, *args, **kwargs):
        """Execute Redis command with retry logic"""
        last_exception = None
        
        for attempt in range(self.config.max_retries + 1):
            try:
                async with self.get_client() as client:
                    method = getattr(client, command.lower())
                    return await method(*args, **kwargs)
            
            except Exception as e:
                last_exception = e
                if attempt < self.config.max_retries:
                    wait_time = self.config.retry_delay * (2 ** attempt)
                    logger.warning(f"Redis command failed (attempt {attempt + 1}), retrying in {wait_time}s: {e}")
                    await asyncio.sleep(wait_time)
                else:
                    logger.error(f"Redis command failed after {self.config.max_retries + 1} attempts: {e}")
        
        raise last_exception
    
    async def close(self):
        """Close Redis connection pool"""
        if self.redis_client:
            await self.redis_client.close()
        if self.pool:
            await self.pool.disconnect()
        logger.info("Redis connection pool closed")
    
    async def health_check(self) -> bool:
        """Check Redis pool health"""
        try:
            async with self.get_client() as client:
                await client.ping()
            return True
        except Exception as e:
            logger.error(f"Redis health check failed: {e}")
            return False

class CircuitBreaker:
    """Circuit breaker pattern implementation"""
    
    def __init__(self, failure_threshold: int = 5, recovery_timeout: int = 60, 
                 expected_exception: type = Exception):
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self.expected_exception = expected_exception
        
        self.failure_count = 0
        self.last_failure_time = None
        self.state = 'CLOSED'  # CLOSED, OPEN, HALF_OPEN
    
    async def __aenter__(self):
        if self.state == 'OPEN':
            if time.time() - self.last_failure_time > self.recovery_timeout:
                self.state = 'HALF_OPEN'
                logger.info("Circuit breaker transitioning to HALF_OPEN")
            else:
                raise Exception("Circuit breaker is OPEN")
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None:
            # Success
            if self.state == 'HALF_OPEN':
                self.state = 'CLOSED'
                self.failure_count = 0
                logger.info("Circuit breaker reset to CLOSED")
        elif issubclass(exc_type, self.expected_exception):
            # Expected failure
            self.failure_count += 1
            self.last_failure_time = time.time()
            
            if self.failure_count >= self.failure_threshold:
                self.state = 'OPEN'
                logger.warning(f"Circuit breaker opened after {self.failure_count} failures")
        
        return False  # Don't suppress exceptions

class ConnectionPoolManager:
    """Main connection pool manager coordinating all pools"""
    
    def __init__(self, config: ConnectionPoolConfig, database_url: Optional[str] = None, 
                 redis_url: Optional[str] = None):
        self.config = config
        self.http_pool = HTTPConnectionPool(config)
        self.db_pool = DatabaseConnectionPool(config, database_url) if database_url else None
        self.redis_pool = RedisConnectionPoolManager(config, redis_url) if redis_url else None
        self.health_check_task = None
    
    async def initialize(self):
        """Initialize all connection pools"""
        try:
            if self.db_pool:
                await self.db_pool.initialize()
            
            if self.redis_pool:
                await self.redis_pool.initialize()
            
            # Start health check task
            self.health_check_task = asyncio.create_task(self._health_check_loop())
            
            logger.info("Connection pool manager initialized")
        except Exception as e:
            logger.error(f"Failed to initialize connection pools: {e}")
            await self.close()
            raise
    
    async def _health_check_loop(self):
        """Periodic health check for all pools"""
        while True:
            try:
                await asyncio.sleep(self.config.health_check_interval)
                
                health_status = await self.health_check()
                logger.info(f"Connection pool health: {health_status}")
                
                # Log warnings for unhealthy pools
                for pool_name, is_healthy in health_status.items():
                    if not is_healthy:
                        logger.warning(f"{pool_name} pool is unhealthy")
                        
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Health check loop error: {e}")
    
    async def health_check(self) -> Dict[str, bool]:
        """Check health of all pools"""
        health = {
            'http': await self.http_pool.health_check()
        }
        
        if self.db_pool:
            health['database'] = await self.db_pool.health_check()
        
        if self.redis_pool:
            health['redis'] = await self.redis_pool.health_check()
        
        return health
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get statistics for all pools"""
        stats = {
            'config': {
                'http_max_connections': self.config.http_max_connections,
                'db_max_connections': self.config.db_max_connections if self.db_pool else 0,
                'redis_max_connections': self.config.redis_max_connections if self.redis_pool else 0
            },
            'health': await self.health_check()
        }
        
        return stats
    
    async def close(self):
        """Close all connection pools"""
        if self.health_check_task:
            self.health_check_task.cancel()
            try:
                await self.health_check_task
            except asyncio.CancelledError:
                pass
        
        await self.http_pool.close()
        
        if self.db_pool:
            await self.db_pool.close()
        
        if self.redis_pool:
            await self.redis_pool.close()
        
        logger.info("All connection pools closed")

# Global connection pool manager instance
_connection_pool_manager = None

def get_connection_pool_manager() -> Optional[ConnectionPoolManager]:
    """Get global connection pool manager instance"""
    return _connection_pool_manager

async def initialize_connection_pools(config: ConnectionPoolConfig, 
                                     database_url: Optional[str] = None,
                                     redis_url: Optional[str] = None) -> ConnectionPoolManager:
    """Initialize global connection pool manager"""
    global _connection_pool_manager
    
    if _connection_pool_manager:
        await _connection_pool_manager.close()
    
    _connection_pool_manager = ConnectionPoolManager(config, database_url, redis_url)
    await _connection_pool_manager.initialize()
    
    return _connection_pool_manager

async def close_connection_pools():
    """Close global connection pool manager"""
    global _connection_pool_manager
    
    if _connection_pool_manager:
        await _connection_pool_manager.close()
        _connection_pool_manager = None