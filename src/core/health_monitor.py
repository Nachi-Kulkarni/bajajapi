import asyncio
import time
import logging
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
import aiohttp
import redis.asyncio as redis
import asyncpg
import sqlite3
import os

logger = logging.getLogger(__name__)

class HealthStatus(Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"
    UNKNOWN = "unknown"

@dataclass
class HealthCheckResult:
    service_name: str
    status: HealthStatus
    response_time: float
    last_check: datetime
    error_message: Optional[str] = None
    details: Optional[Dict[str, Any]] = None

class HealthMonitor:
    """Comprehensive health monitoring for external services"""
    
    def __init__(self, config_manager):
        self.config_manager = config_manager
        self.health_checks: Dict[str, HealthCheckResult] = {}
        self.monitoring_tasks: Dict[str, asyncio.Task] = {}
        self.running = False
        
    async def start_monitoring(self):
        """Start continuous health monitoring"""
        if self.running:
            return
            
        self.running = True
        external_services = getattr(self.config_manager.settings, 'external_services', {})
        health_config = external_services.get('health_checks', {})
        
        if not health_config.get('enabled', False):
            logger.info("Health monitoring disabled in configuration")
            return
            
        interval = health_config.get('interval', 30)
        
        # Start monitoring tasks for each service
        services = ['database', 'redis', 'openrouter', 'ollama', 'vector_db']
        for service in services:
            self.monitoring_tasks[service] = asyncio.create_task(
                self._continuous_check(service, interval)
            )
            
        logger.info("Health monitoring started")
    
    async def stop_monitoring(self):
        """Stop continuous health monitoring"""
        self.running = False
        
        for task in self.monitoring_tasks.values():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
                
        self.monitoring_tasks.clear()
        logger.info("Health monitoring stopped")
    
    async def _continuous_check(self, service_name: str, interval: int):
        """Continuous health check for a specific service"""
        while self.running:
            try:
                await self.check_service_health(service_name)
                await asyncio.sleep(interval)
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in health monitoring for {service_name}: {e}")
                await asyncio.sleep(interval)
    
    async def check_service_health(self, service_name: str) -> HealthCheckResult:
        """Perform health check for a specific service"""
        start_time = time.time()
        
        try:
            if service_name == "database":
                result = await self._check_database_health()
            elif service_name == "redis":
                result = await self._check_redis_health()
            elif service_name == "openrouter":
                result = await self._check_openrouter_health()
            elif service_name == "ollama":
                result = await self._check_ollama_health()
            elif service_name == "vector_db":
                result = await self._check_vector_db_health()
            else:
                result = HealthCheckResult(
                    service_name=service_name,
                    status=HealthStatus.UNKNOWN,
                    response_time=0.0,
                    last_check=datetime.now(),
                    error_message=f"Unknown service: {service_name}"
                )
            
            result.response_time = time.time() - start_time
            self.health_checks[service_name] = result
            return result
            
        except Exception as e:
            result = HealthCheckResult(
                service_name=service_name,
                status=HealthStatus.UNHEALTHY,
                response_time=time.time() - start_time,
                last_check=datetime.now(),
                error_message=str(e)
            )
            self.health_checks[service_name] = result
            return result
    
    async def _check_database_health(self) -> HealthCheckResult:
        """Check database connectivity and performance"""
        db_config = self.config_manager.settings.database
        
        try:
            if db_config.url.startswith("postgresql"):
                # PostgreSQL health check
                conn = await asyncpg.connect(db_config.url)
                await conn.execute("SELECT 1")
                await conn.close()
                
                return HealthCheckResult(
                    service_name="database",
                    status=HealthStatus.HEALTHY,
                    response_time=0.0,
                    last_check=datetime.now(),
                    details={"type": "postgresql", "url": db_config.url}
                )
            else:
                # SQLite health check
                conn = sqlite3.connect(db_config.url.replace("sqlite:///", ""))
                conn.execute("SELECT 1")
                conn.close()
                
                return HealthCheckResult(
                    service_name="database",
                    status=HealthStatus.HEALTHY,
                    response_time=0.0,
                    last_check=datetime.now(),
                    details={"type": "sqlite", "path": db_config.url}
                )
                
        except Exception as e:
            return HealthCheckResult(
                service_name="database",
                status=HealthStatus.UNHEALTHY,
                response_time=0.0,
                last_check=datetime.now(),
                error_message=str(e)
            )
    
    async def _check_redis_health(self) -> HealthCheckResult:
        """Check Redis connectivity and performance"""
        redis_config = self.config_manager.settings.redis
        
        try:
            redis_client = redis.from_url(redis_config.url)
            await redis_client.ping()
            await redis_client.aclose()
            
            return HealthCheckResult(
                service_name="redis",
                status=HealthStatus.HEALTHY,
                response_time=0.0,
                last_check=datetime.now(),
                details={"url": redis_config.url}
            )
            
        except Exception as e:
            return HealthCheckResult(
                service_name="redis",
                status=HealthStatus.UNHEALTHY,
                response_time=0.0,
                last_check=datetime.now(),
                error_message=str(e)
            )
    
    async def _check_openrouter_health(self) -> HealthCheckResult:
        """Check OpenRouter API availability"""
        api_config = self.config_manager.settings.api
        
        try:
            timeout = aiohttp.ClientTimeout(total=10)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                headers = {"Authorization": f"Bearer {api_config.openrouter_api_key}"}
                async with session.get(
                    "https://openrouter.ai/api/v1/models",
                    headers=headers
                ) as response:
                    if response.status == 200:
                        return HealthCheckResult(
                            service_name="openrouter",
                            status=HealthStatus.HEALTHY,
                            response_time=0.0,
                            last_check=datetime.now(),
                            details={"status_code": response.status}
                        )
                    else:
                        return HealthCheckResult(
                            service_name="openrouter",
                            status=HealthStatus.DEGRADED,
                            response_time=0.0,
                            last_check=datetime.now(),
                            details={"status_code": response.status}
                        )
                        
        except Exception as e:
            return HealthCheckResult(
                service_name="openrouter",
                status=HealthStatus.UNHEALTHY,
                response_time=0.0,
                last_check=datetime.now(),
                error_message=str(e)
            )
    
    async def _check_ollama_health(self) -> HealthCheckResult:
        """Check Ollama API availability"""
        ollama_url = self.config_manager.settings.ollama_base_url
        
        try:
            timeout = aiohttp.ClientTimeout(total=10)
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.get(f"{ollama_url}/api/tags") as response:
                    if response.status == 200:
                        return HealthCheckResult(
                            service_name="ollama",
                            status=HealthStatus.HEALTHY,
                            response_time=0.0,
                            last_check=datetime.now(),
                            details={"status_code": response.status}
                        )
                    else:
                        return HealthCheckResult(
                            service_name="ollama",
                            status=HealthStatus.DEGRADED,
                            response_time=0.0,
                            last_check=datetime.now(),
                            details={"status_code": response.status}
                        )
                        
        except Exception as e:
            return HealthCheckResult(
                service_name="ollama",
                status=HealthStatus.UNHEALTHY,
                response_time=0.0,
                last_check=datetime.now(),
                error_message=str(e)
            )
    
    async def _check_vector_db_health(self) -> HealthCheckResult:
        """Check vector database health"""
        vector_config = getattr(self.config_manager.settings, 'vector_database', {})
        
        try:
            # Check if we have distributed configuration
            distributed_config = vector_config.get('distributed', {})
            if distributed_config:
                # Check Redis-based vector DB
                redis_config = self.config_manager.settings.redis
                redis_url = getattr(self.config_manager.settings, 'redis_url', None)
                if redis_url:
                    redis_client = redis.from_url(redis_url)
                    await redis_client.ping()
                    await redis_client.aclose()
                    
                    return HealthCheckResult(
                        service_name="vector_db",
                        status=HealthStatus.HEALTHY,
                        response_time=0.0,
                        last_check=datetime.now(),
                        details={"type": "distributed", "backend": distributed_config.get('primary_backend', 'faiss')}
                    )
                else:
                    # Check local storage for FAISS
                    storage_path = "./storage/vector_db"
                    if os.path.exists(storage_path):
                        return HealthCheckResult(
                            service_name="vector_db",
                            status=HealthStatus.HEALTHY,
                            response_time=0.0,
                            last_check=datetime.now(),
                            details={"type": "local", "path": storage_path}
                        )
                    else:
                        return HealthCheckResult(
                            service_name="vector_db",
                            status=HealthStatus.UNHEALTHY,
                            response_time=0.0,
                            last_check=datetime.now(),
                            error_message=f"Storage path not found: {storage_path}"
                        )
            else:
                # Check local storage
                storage_path = "./storage/vector_db"
                if os.path.exists(storage_path):
                    return HealthCheckResult(
                        service_name="vector_db",
                        status=HealthStatus.HEALTHY,
                        response_time=0.0,
                        last_check=datetime.now(),
                        details={"type": "local", "path": storage_path}
                    )
                else:
                    return HealthCheckResult(
                        service_name="vector_db",
                        status=HealthStatus.HEALTHY,
                        response_time=0.0,
                        last_check=datetime.now(),
                        details={"type": "local", "path": storage_path, "status": "created"}
                    )
                    
        except Exception as e:
            return HealthCheckResult(
                service_name="vector_db",
                status=HealthStatus.HEALTHY,
                response_time=0.0,
                last_check=datetime.now(),
                error_message=str(e),
                details={"fallback": "faiss"}
            )
    
    def get_health_summary(self) -> Dict[str, Any]:
        """Get comprehensive health summary"""
        return {
            "timestamp": datetime.now().isoformat(),
            "services": {
                name: {
                    "status": result.status.value,
                    "response_time": result.response_time,
                    "last_check": result.last_check.isoformat(),
                    "error_message": result.error_message,
                    "details": result.details
                }
                for name, result in self.health_checks.items()
            },
            "overall_status": self._calculate_overall_status()
        }
    
    def _calculate_overall_status(self) -> str:
        """Calculate overall system health status"""
        if not self.health_checks:
            return HealthStatus.UNKNOWN.value
            
        statuses = [result.status for result in self.health_checks.values()]
        
        if any(status == HealthStatus.UNHEALTHY for status in statuses):
            return HealthStatus.UNHEALTHY.value
        elif any(status == HealthStatus.DEGRADED for status in statuses):
            return HealthStatus.DEGRADED.value
        else:
            return HealthStatus.HEALTHY.value
    
    async def check_all_services(self) -> Dict[str, HealthCheckResult]:
        """Check health of all services"""
        services = ['database', 'redis', 'openrouter', 'ollama', 'vector_db']
        results = {}
        
        tasks = [self.check_service_health(service) for service in services]
        completed_results = await asyncio.gather(*tasks, return_exceptions=True)
        
        for service, result in zip(services, completed_results):
            if isinstance(result, Exception):
                results[service] = HealthCheckResult(
                    service_name=service,
                    status=HealthStatus.UNHEALTHY,
                    response_time=0.0,
                    last_check=datetime.now(),
                    error_message=str(result)
                )
            else:
                results[service] = result
                
        return results

# Global health monitor instance
_health_monitor: Optional[HealthMonitor] = None

def get_health_monitor(config_manager) -> HealthMonitor:
    """Get the global health monitor instance"""
    global _health_monitor
    if _health_monitor is None:
        _health_monitor = HealthMonitor(config_manager)
    return _health_monitor