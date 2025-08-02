import logging
from typing import Dict, List, Set, Any, Optional
from enum import Enum
from dataclasses import dataclass
from .service_registry import ServiceRegistry, ServiceCriticality

logger = logging.getLogger(__name__)

class OperationalMode(Enum):
    """Application operational modes"""
    FULL = "full"                    # All services available
    DEGRADED = "degraded"            # Some non-critical services unavailable
    MINIMAL = "minimal"              # Only critical services available
    EMERGENCY = "emergency"          # Basic functionality only, no external dependencies
    MAINTENANCE = "maintenance"      # Limited functionality during maintenance

@dataclass
class ModeCapabilities:
    """Defines what capabilities are available in each mode"""
    mode: OperationalMode
    description: str
    enabled_endpoints: Set[str]
    disabled_endpoints: Set[str]
    required_services: Set[str]
    optional_services: Set[str]
    feature_flags: Dict[str, bool]
    performance_limits: Dict[str, Any]

class OperationalModeManager:
    """Manages application operational modes based on service availability"""
    
    def __init__(self, service_registry: ServiceRegistry):
        self.service_registry = service_registry
        self.current_mode = OperationalMode.EMERGENCY
        self.mode_capabilities = self._define_mode_capabilities()
        self._mode_change_callbacks = []
    
    def _define_mode_capabilities(self) -> Dict[OperationalMode, ModeCapabilities]:
        """Define capabilities for each operational mode"""
        return {
            OperationalMode.FULL: ModeCapabilities(
                mode=OperationalMode.FULL,
                description="All services available - full functionality",
                enabled_endpoints={
                    "/", "/health", "/docs", "/redoc", "/openapi.json",
                    "/hackrx/run", "/hackrx/run/detailed",
                    "/stats", "/admin/cleanup", "/admin/embedding-pipeline/trigger",
                    "/admin/embedding-pipeline/update", "/admin/embedding-pipeline/status",
                    "/tasks/submit/document-processing", "/tasks/submit/query-processing",
                    "/system/stats", "/system/maintenance/vector-db"
                },
                disabled_endpoints=set(),
                required_services={"database", "vector_db", "rag_service"},
                optional_services={"redis", "connection_pool", "task_queue"},
                feature_flags={
                    "advanced_rag": True,
                    "async_processing": True,
                    "caching": True,
                    "detailed_responses": True,
                    "admin_functions": True,
                    "background_tasks": True
                },
                performance_limits={
                    "max_concurrent_requests": 100,
                    "request_timeout": 300,
                    "max_document_size": 50 * 1024 * 1024  # 50MB
                }
            ),
            
            OperationalMode.DEGRADED: ModeCapabilities(
                mode=OperationalMode.DEGRADED,
                description="Some services unavailable - reduced functionality",
                enabled_endpoints={
                    "/", "/health", "/docs", "/redoc", "/openapi.json",
                    "/hackrx/run", "/hackrx/run/detailed",
                    "/stats", "/admin/cleanup"
                },
                disabled_endpoints={
                    "/admin/embedding-pipeline/trigger",
                    "/admin/embedding-pipeline/update",
                    "/tasks/submit/document-processing",
                    "/tasks/submit/query-processing",
                    "/system/maintenance/vector-db"
                },
                required_services={"database", "rag_service"},
                optional_services={"vector_db", "redis", "connection_pool"},
                feature_flags={
                    "advanced_rag": True,
                    "async_processing": False,
                    "caching": False,
                    "detailed_responses": True,
                    "admin_functions": False,
                    "background_tasks": False
                },
                performance_limits={
                    "max_concurrent_requests": 50,
                    "request_timeout": 180,
                    "max_document_size": 20 * 1024 * 1024  # 20MB
                }
            ),
            
            OperationalMode.MINIMAL: ModeCapabilities(
                mode=OperationalMode.MINIMAL,
                description="Only critical services available - basic functionality",
                enabled_endpoints={
                    "/", "/health", "/docs", "/redoc", "/openapi.json",
                    "/hackrx/run", "/stats"
                },
                disabled_endpoints={
                    "/hackrx/run/detailed", "/admin/cleanup",
                    "/admin/embedding-pipeline/trigger",
                    "/admin/embedding-pipeline/update",
                    "/admin/embedding-pipeline/status",
                    "/tasks/submit/document-processing",
                    "/tasks/submit/query-processing",
                    "/system/stats", "/system/maintenance/vector-db"
                },
                required_services={"rag_service"},
                optional_services=set(),
                feature_flags={
                    "advanced_rag": False,
                    "async_processing": False,
                    "caching": False,
                    "detailed_responses": False,
                    "admin_functions": False,
                    "background_tasks": False
                },
                performance_limits={
                    "max_concurrent_requests": 20,
                    "request_timeout": 120,
                    "max_document_size": 10 * 1024 * 1024  # 10MB
                }
            ),
            
            OperationalMode.EMERGENCY: ModeCapabilities(
                mode=OperationalMode.EMERGENCY,
                description="Emergency mode - no external dependencies",
                enabled_endpoints={"/", "/health"},
                disabled_endpoints={
                    "/hackrx/run", "/hackrx/run/detailed", "/stats",
                    "/admin/cleanup", "/admin/embedding-pipeline/trigger",
                    "/admin/embedding-pipeline/update",
                    "/admin/embedding-pipeline/status",
                    "/tasks/submit/document-processing",
                    "/tasks/submit/query-processing",
                    "/system/stats", "/system/maintenance/vector-db"
                },
                required_services=set(),
                optional_services=set(),
                feature_flags={
                    "advanced_rag": False,
                    "async_processing": False,
                    "caching": False,
                    "detailed_responses": False,
                    "admin_functions": False,
                    "background_tasks": False
                },
                performance_limits={
                    "max_concurrent_requests": 5,
                    "request_timeout": 30,
                    "max_document_size": 1 * 1024 * 1024  # 1MB
                }
            ),
            
            OperationalMode.MAINTENANCE: ModeCapabilities(
                mode=OperationalMode.MAINTENANCE,
                description="Maintenance mode - limited functionality",
                enabled_endpoints={"/", "/health", "/stats"},
                disabled_endpoints={
                    "/hackrx/run", "/hackrx/run/detailed",
                    "/admin/cleanup", "/admin/embedding-pipeline/trigger",
                    "/admin/embedding-pipeline/update",
                    "/admin/embedding-pipeline/status",
                    "/tasks/submit/document-processing",
                    "/tasks/submit/query-processing",
                    "/system/maintenance/vector-db"
                },
                required_services=set(),
                optional_services={"database"},
                feature_flags={
                    "advanced_rag": False,
                    "async_processing": False,
                    "caching": False,
                    "detailed_responses": False,
                    "admin_functions": False,
                    "background_tasks": False
                },
                performance_limits={
                    "max_concurrent_requests": 10,
                    "request_timeout": 60,
                    "max_document_size": 5 * 1024 * 1024  # 5MB
                }
            )
        }
    
    def determine_operational_mode(self) -> OperationalMode:
        """Determine the appropriate operational mode based on service availability"""
        available_services = set(self.service_registry.get_available_services())
        critical_services_status = self.service_registry.get_critical_services_status()
        
        # Check if all critical services are available
        all_critical_available = all(critical_services_status.values())
        
        # Count available services by criticality
        critical_count = sum(1 for name, available in critical_services_status.items() if available)
        total_critical = len(critical_services_status)
        
        # More tolerant operational mode determination
        # Check for core services needed for basic functionality
        has_vector_db = "vector_database" in available_services or "vector_db" in available_services
        has_database = "database" in available_services
        has_rag_service = "rag_service" in available_services
        has_task_queue = "task_queue" in available_services
        has_redis = "redis" in available_services
        has_connection_pool = "connection_pool" in available_services
        
        # Determine mode based on service availability with more graceful degradation
        # In development, be more tolerant of missing Redis/external services
        if has_rag_service and has_vector_db and has_database:
            if has_task_queue and has_connection_pool:
                # Full mode if we have core services + task queue + connection pool
                # Redis is optional in development
                new_mode = OperationalMode.FULL
            else:
                new_mode = OperationalMode.DEGRADED
        elif (has_vector_db and has_database) or has_rag_service:
            # Can operate in minimal mode if we have either vector DB + database OR rag service
            new_mode = OperationalMode.MINIMAL
        elif has_connection_pool or has_database or has_vector_db:
            # If we have any core infrastructure, stay in minimal rather than emergency
            logger.warning("Limited services available, operating in minimal mode")
            new_mode = OperationalMode.MINIMAL
        else:
            # Only enter emergency mode if no core services are available
            logger.error("No core services available, entering emergency mode")
            new_mode = OperationalMode.EMERGENCY
        
        # Update current mode if changed
        if new_mode != self.current_mode:
            old_mode = self.current_mode
            self.current_mode = new_mode
            logger.info(f"Operational mode changed: {old_mode.value} -> {new_mode.value}")
            self._notify_mode_change(old_mode, new_mode)
        
        return self.current_mode
    
    def get_current_mode(self) -> OperationalMode:
        """Get the current operational mode"""
        return self.current_mode
    
    def get_mode_capabilities(self, mode: OperationalMode = None) -> ModeCapabilities:
        """Get capabilities for a specific mode (or current mode)"""
        if mode is None:
            mode = self.current_mode
        return self.mode_capabilities[mode]
    
    def is_endpoint_enabled(self, endpoint: str, mode: OperationalMode = None) -> bool:
        """Check if an endpoint is enabled in the current (or specified) mode"""
        capabilities = self.get_mode_capabilities(mode)
        return endpoint in capabilities.enabled_endpoints
    
    def is_feature_enabled(self, feature: str, mode: OperationalMode = None) -> bool:
        """Check if a feature is enabled in the current (or specified) mode"""
        capabilities = self.get_mode_capabilities(mode)
        return capabilities.feature_flags.get(feature, False)
    
    def get_performance_limit(self, limit_name: str, mode: OperationalMode = None) -> Any:
        """Get a performance limit for the current (or specified) mode"""
        capabilities = self.get_mode_capabilities(mode)
        return capabilities.performance_limits.get(limit_name)
    
    def can_handle_request(self, endpoint: str, mode: OperationalMode = None) -> tuple[bool, str]:
        """Check if a request can be handled in the current mode"""
        if mode is None:
            mode = self.current_mode
        
        capabilities = self.get_mode_capabilities(mode)
        
        if endpoint in capabilities.disabled_endpoints:
            return False, f"Endpoint disabled in {mode.value} mode"
        
        if endpoint not in capabilities.enabled_endpoints:
            return False, f"Endpoint not available in {mode.value} mode"
        
        # Check if required services are available
        for service in capabilities.required_services:
            if not self.service_registry.is_service_available(service):
                return False, f"Required service '{service}' not available"
        
        return True, "Request can be handled"
    
    def add_mode_change_callback(self, callback):
        """Add a callback to be called when operational mode changes"""
        self._mode_change_callbacks.append(callback)
    
    def _notify_mode_change(self, old_mode: OperationalMode, new_mode: OperationalMode):
        """Notify all callbacks about mode change"""
        for callback in self._mode_change_callbacks:
            try:
                callback(old_mode, new_mode)
            except Exception as e:
                logger.error(f"Error in mode change callback: {e}")
    
    def get_mode_summary(self) -> Dict[str, Any]:
        """Get a summary of the current operational mode"""
        capabilities = self.get_mode_capabilities()
        available_services = self.service_registry.get_available_services()
        failed_services = self.service_registry.get_failed_services()
        
        return {
            "current_mode": self.current_mode.value,
            "description": capabilities.description,
            "enabled_endpoints": list(capabilities.enabled_endpoints),
            "disabled_endpoints": list(capabilities.disabled_endpoints),
            "feature_flags": capabilities.feature_flags,
            "performance_limits": capabilities.performance_limits,
            "service_status": {
                "available": available_services,
                "failed": failed_services,
                "required_for_mode": list(capabilities.required_services),
                "optional_for_mode": list(capabilities.optional_services)
            }
        }
    
    def force_mode(self, mode: OperationalMode, reason: str = "Manual override"):
        """Force the application into a specific operational mode"""
        old_mode = self.current_mode
        self.current_mode = mode
        logger.warning(f"Operational mode forced: {old_mode.value} -> {mode.value}. Reason: {reason}")
        self._notify_mode_change(old_mode, mode)

# Global operational mode manager instance
_operational_mode_manager: Optional['OperationalModeManager'] = None

def get_operational_mode_manager(service_registry: ServiceRegistry = None) -> 'OperationalModeManager':
    """Get the global operational mode manager instance"""
    global _operational_mode_manager
    if _operational_mode_manager is None:
        if service_registry is None:
            from .service_registry import get_service_registry
            service_registry = get_service_registry()
        _operational_mode_manager = OperationalModeManager(service_registry)
    return _operational_mode_manager

def reset_operational_mode_manager() -> None:
    """Reset the global operational mode manager (mainly for testing)"""
    global _operational_mode_manager
    _operational_mode_manager = None