import asyncio
import logging
from typing import Dict, List, Optional, Any, Callable, Awaitable
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

class ServiceStatus(Enum):
    """Service status enumeration"""
    UNKNOWN = "unknown"
    INITIALIZING = "initializing"
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    FAILED = "failed"
    DISABLED = "disabled"

class ServiceCriticality(Enum):
    """Service criticality levels"""
    CRITICAL = "critical"      # App cannot function without this
    IMPORTANT = "important"    # App functionality significantly reduced
    OPTIONAL = "optional"      # Nice-to-have features

@dataclass
class ServiceInfo:
    """Information about a registered service"""
    name: str
    instance: Any
    criticality: ServiceCriticality
    dependencies: List[str] = field(default_factory=list)
    health_check: Optional[Callable[[], Awaitable[bool]]] = None
    status: ServiceStatus = ServiceStatus.UNKNOWN
    last_health_check: Optional[datetime] = None
    failure_count: int = 0
    initialization_time: Optional[datetime] = None
    error_message: Optional[str] = None

class ServiceRegistry:
    """Registry for tracking service availability and health"""
    
    def __init__(self):
        self.services: Dict[str, ServiceInfo] = {}
        self.health_check_interval = 60  # seconds
        self.max_failure_count = 3
        self._health_monitor_task: Optional[asyncio.Task] = None
        self._shutdown_event = asyncio.Event()
    
    def register_service(
        self,
        name: str,
        instance: Any,
        criticality: ServiceCriticality,
        dependencies: Optional[List[str]] = None,
        health_check: Optional[Callable[[], Awaitable[bool]]] = None
    ) -> None:
        """Register a service with the registry"""
        self.services[name] = ServiceInfo(
            name=name,
            instance=instance,
            criticality=criticality,
            dependencies=dependencies or [],
            health_check=health_check
        )
        logger.info(f"Registered service '{name}' with criticality {criticality.value}")
    
    def update_service_status(
        self,
        name: str,
        status: ServiceStatus,
        error_message: Optional[str] = None
    ) -> None:
        """Update service status"""
        if name in self.services:
            service = self.services[name]
            old_status = service.status
            service.status = status
            service.error_message = error_message
            
            if status == ServiceStatus.HEALTHY:
                service.failure_count = 0
                if old_status != ServiceStatus.HEALTHY:
                    logger.info(f"Service '{name}' recovered and is now healthy")
            elif status == ServiceStatus.FAILED:
                service.failure_count += 1
                logger.warning(f"Service '{name}' failed (count: {service.failure_count}): {error_message}")
            
            if old_status != status:
                logger.info(f"Service '{name}' status changed: {old_status.value} -> {status.value}")
    
    def is_service_available(self, name: str) -> bool:
        """Check if a service is available and healthy"""
        if name not in self.services:
            return False
        
        service = self.services[name]
        return service.status in [ServiceStatus.HEALTHY, ServiceStatus.DEGRADED]
    
    def is_service_critical(self, name: str) -> bool:
        """Check if a service is critical"""
        if name not in self.services:
            return False
        return self.services[name].criticality == ServiceCriticality.CRITICAL
    
    def get_service_status(self, name: str) -> Optional[ServiceStatus]:
        """Get service status"""
        if name not in self.services:
            return None
        return self.services[name].status
    
    def get_service_instance(self, name: str) -> Optional[Any]:
        """Get service instance"""
        if name not in self.services and self.is_service_available(name):
            return None
        return self.services[name].instance
    
    def get_available_services(self) -> List[str]:
        """Get list of available services"""
        return [
            name for name, service in self.services.items()
            if service.status in [ServiceStatus.HEALTHY, ServiceStatus.DEGRADED]
        ]
    
    def get_failed_services(self) -> List[str]:
        """Get list of failed services"""
        return [
            name for name, service in self.services.items()
            if service.status == ServiceStatus.FAILED
        ]
    
    def get_critical_services_status(self) -> Dict[str, bool]:
        """Get status of all critical services"""
        return {
            name: self.is_service_available(name)
            for name, service in self.services.items()
            if service.criticality == ServiceCriticality.CRITICAL
        }
    
    def check_dependencies(self, service_name: str) -> bool:
        """Check if all dependencies for a service are available"""
        if service_name not in self.services:
            return False
        
        service_info = self.services[service_name]
        for dependency in service_info.dependencies:
            if not self.is_service_available(dependency):
                logger.warning(f"Service {service_name} dependency {dependency} not available")
                return False
        
        return True
    
    def get_initialization_order(self, service_names: List[str]) -> List[str]:
        """Get services in dependency order using topological sort"""
        # Filter to only include services that are registered
        available_services = [name for name in service_names if name in self.services]
        
        # Build dependency graph
        graph = {name: [] for name in available_services}
        in_degree = {name: 0 for name in available_services}
        
        for service_name in available_services:
            service_info = self.services[service_name]
            for dependency in service_info.dependencies:
                if dependency in available_services:
                    graph[dependency].append(service_name)
                    in_degree[service_name] += 1
        
        # Topological sort using Kahn's algorithm
        queue = [name for name in available_services if in_degree[name] == 0]
        result = []
        
        while queue:
            current = queue.pop(0)
            result.append(current)
            
            for neighbor in graph[current]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)
        
        # Check for circular dependencies
        if len(result) != len(available_services):
            logger.warning("Circular dependency detected in services")
            # Return services without dependencies first, then others
            return available_services
        
        return result
    
    async def perform_health_check(self, service_name: str) -> bool:
        """Perform health check for a specific service"""
        if service_name not in self.services:
            return False
        
        service = self.services[service_name]
        if not service.health_check:
            # No health check defined, assume healthy if status is not failed
            return service.status != ServiceStatus.FAILED
        
        try:
            is_healthy = await service.health_check()
            service.last_health_check = datetime.now()
            
            if is_healthy:
                if service.status == ServiceStatus.FAILED:
                    self.update_service_status(service_name, ServiceStatus.HEALTHY)
                return True
            else:
                self.update_service_status(
                    service_name, 
                    ServiceStatus.FAILED, 
                    "Health check failed"
                )
                return False
                
        except Exception as e:
            logger.error(f"Health check failed for service '{service_name}': {e}")
            self.update_service_status(
                service_name, 
                ServiceStatus.FAILED, 
                f"Health check exception: {str(e)}"
            )
            return False
    
    async def perform_all_health_checks(self) -> Dict[str, bool]:
        """Perform health checks for all services"""
        results = {}
        for service_name in self.services.keys():
            results[service_name] = await self.perform_health_check(service_name)
        return results
    
    def start_health_monitoring(self) -> None:
        """Start continuous health monitoring"""
        if self._health_monitor_task and not self._health_monitor_task.done():
            logger.warning("Health monitoring already running")
            return
        
        self._health_monitor_task = asyncio.create_task(self._health_monitor_loop())
        logger.info("Started health monitoring")
    
    async def stop_health_monitoring(self) -> None:
        """Stop health monitoring"""
        self._shutdown_event.set()
        if self._health_monitor_task:
            try:
                await asyncio.wait_for(self._health_monitor_task, timeout=5.0)
            except asyncio.TimeoutError:
                self._health_monitor_task.cancel()
                try:
                    await self._health_monitor_task
                except asyncio.CancelledError:
                    pass
        logger.info("Stopped health monitoring")
    
    async def _health_monitor_loop(self) -> None:
        """Continuous health monitoring loop"""
        while not self._shutdown_event.is_set():
            try:
                await self.perform_all_health_checks()
                await asyncio.wait_for(
                    self._shutdown_event.wait(), 
                    timeout=self.health_check_interval
                )
            except asyncio.TimeoutError:
                continue  # Normal timeout, continue monitoring
            except Exception as e:
                logger.error(f"Error in health monitoring loop: {e}")
                await asyncio.sleep(10)  # Wait before retrying
    
    def get_service_stats(self) -> Dict[str, Any]:
        """Get comprehensive service statistics"""
        stats = {
            "total_services": len(self.services),
            "healthy_services": len([s for s in self.services.values() if s.status == ServiceStatus.HEALTHY]),
            "failed_services": len([s for s in self.services.values() if s.status == ServiceStatus.FAILED]),
            "critical_services_healthy": all(
                s.status in [ServiceStatus.HEALTHY, ServiceStatus.DEGRADED]
                for s in self.services.values()
                if s.criticality == ServiceCriticality.CRITICAL
            ),
            "services": {}
        }
        
        for name, service in self.services.items():
            stats["services"][name] = {
                "status": service.status.value,
                "criticality": service.criticality.value,
                "failure_count": service.failure_count,
                "last_health_check": service.last_health_check.isoformat() if service.last_health_check else None,
                "initialization_time": service.initialization_time.isoformat() if service.initialization_time else None,
                "error_message": service.error_message,
                "dependencies": service.dependencies
            }
        
        return stats

# Global service registry instance
_service_registry: Optional[ServiceRegistry] = None

def get_service_registry() -> ServiceRegistry:
    """Get the global service registry instance"""
    global _service_registry
    if _service_registry is None:
        _service_registry = ServiceRegistry()
    return _service_registry

def reset_service_registry() -> None:
    """Reset the global service registry (mainly for testing)"""
    global _service_registry
    _service_registry = None