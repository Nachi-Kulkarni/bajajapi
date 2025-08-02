import asyncio
import time
import logging
from typing import Dict, Any, Optional, Callable, Awaitable
from enum import Enum
from dataclasses import dataclass
from contextlib import asynccontextmanager

logger = logging.getLogger(__name__)

class CircuitState(Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"

@dataclass
class CircuitBreakerConfig:
    failure_threshold: int = 3
    recovery_timeout: int = 30
    timeout: int = 10
    max_retries: int = 2
    success_threshold: int = 2

class CircuitBreaker:
    """Circuit breaker implementation for external service calls"""
    
    def __init__(self, name: str, config: CircuitBreakerConfig):
        self.name = name
        self.config = config
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.success_count = 0
        self.last_failure_time = None
        self.lock = asyncio.Lock()
        
    async def call(self, func: Callable[[], Awaitable[Any]], *args, **kwargs) -> Any:
        """Execute a function with circuit breaker protection"""
        async with self.lock:
            if self.state == CircuitState.OPEN:
                if self._should_attempt_reset():
                    self.state = CircuitState.HALF_OPEN
                    logger.info(f"Circuit breaker {self.name} moving to HALF_OPEN state")
                else:
                    raise Exception(f"Circuit breaker {self.name} is OPEN")
            
            try:
                result = await asyncio.wait_for(
                    func(*args, **kwargs),
                    timeout=self.config.timeout
                )
                
                if self.state == CircuitState.HALF_OPEN:
                    self.success_count += 1
                    if self.success_count >= self.config.success_threshold:
                        self.state = CircuitState.CLOSED
                        self.failure_count = 0
                        self.success_count = 0
                        logger.info(f"Circuit breaker {self.name} reset to CLOSED state")
                else:
                    self.failure_count = 0
                    
                return result
                
            except Exception as e:
                self.failure_count += 1
                self.last_failure_time = time.time()
                
                if self.state == CircuitState.HALF_OPEN:
                    self.state = CircuitState.OPEN
                    logger.warning(f"Circuit breaker {self.name} failed in HALF_OPEN, returning to OPEN")
                elif self.failure_count >= self.config.failure_threshold:
                    self.state = CircuitState.OPEN
                    logger.error(f"Circuit breaker {self.name} opened due to {self.failure_count} failures")
                
                raise e
    
    def _should_attempt_reset(self) -> bool:
        """Check if enough time has passed to attempt reset"""
        if self.last_failure_time is None:
            return True
        
        return time.time() - self.last_failure_time >= self.config.recovery_timeout
    
    def get_state(self) -> Dict[str, Any]:
        """Get current circuit breaker state"""
        return {
            "name": self.name,
            "state": self.state.value,
            "failure_count": self.failure_count,
            "success_count": self.success_count,
            "last_failure_time": self.last_failure_time,
            "config": {
                "failure_threshold": self.config.failure_threshold,
                "recovery_timeout": self.config.recovery_timeout,
                "timeout": self.config.timeout,
                "max_retries": self.config.max_retries
            }
        }

class CircuitBreakerManager:
    """Manages multiple circuit breakers for different services"""
    
    def __init__(self, config_manager):
        self.config_manager = config_manager
        self.circuit_breakers: Dict[str, CircuitBreaker] = {}
        self._initialize_circuit_breakers()
    
    def _initialize_circuit_breakers(self):
        """Initialize circuit breakers from configuration"""
        external_services = getattr(self.config_manager.settings, 'external_services', {})
        circuit_configs = external_services.get('circuit_breakers', {})
        
        for service_name, config_data in circuit_configs.items():
            config = CircuitBreakerConfig(
                failure_threshold=config_data.get('failure_threshold', 3),
                recovery_timeout=config_data.get('recovery_timeout', 30),
                timeout=config_data.get('timeout', 10),
                max_retries=config_data.get('max_retries', 2)
            )
            
            self.circuit_breakers[service_name] = CircuitBreaker(service_name, config)
    
    def get_circuit_breaker(self, service_name: str) -> Optional[CircuitBreaker]:
        """Get circuit breaker for a specific service"""
        return self.circuit_breakers.get(service_name)
    
    async def call_with_circuit_breaker(self, service_name: str, func: Callable[[], Awaitable[Any]], *args, **kwargs) -> Any:
        """Call a function with circuit breaker protection for a specific service"""
        circuit_breaker = self.get_circuit_breaker(service_name)
        if not circuit_breaker:
            return await func(*args, **kwargs)
        
        return await circuit_breaker.call(func, *args, **kwargs)
    
    def get_all_states(self) -> Dict[str, Dict[str, Any]]:
        """Get states of all circuit breakers"""
        return {
            name: breaker.get_state()
            for name, breaker in self.circuit_breakers.items()
        }
    
    def reset_circuit_breaker(self, service_name: str):
        """Manually reset a circuit breaker"""
        if service_name in self.circuit_breakers:
            breaker = self.circuit_breakers[service_name]
            breaker.state = CircuitState.CLOSED
            breaker.failure_count = 0
            breaker.success_count = 0
            breaker.last_failure_time = None
            logger.info(f"Circuit breaker {service_name} manually reset")

# Global circuit breaker manager instance
_circuit_breaker_manager: Optional[CircuitBreakerManager] = None

def get_circuit_breaker_manager(config_manager) -> CircuitBreakerManager:
    """Get the global circuit breaker manager instance"""
    global _circuit_breaker_manager
    if _circuit_breaker_manager is None:
        _circuit_breaker_manager = CircuitBreakerManager(config_manager)
    return _circuit_breaker_manager