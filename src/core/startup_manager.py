import asyncio
import logging
import time
from typing import Dict, List, Optional, Any, Callable
from contextlib import asynccontextmanager
from enum import Enum

from .service_registry import ServiceRegistry, ServiceStatus, ServiceCriticality
from .operational_modes import OperationalModeManager, OperationalMode
from .startup_validators import StartupValidator, ValidationResult
from .health_monitor import HealthMonitor
from .circuit_breaker import CircuitBreakerManager
from .service_mocks import ServiceMockManager

logger = logging.getLogger(__name__)

class StartupPhase(Enum):
    """Phases of the startup process"""
    VALIDATION = "validation"
    SERVICE_DISCOVERY = "service_discovery"
    CRITICAL_SERVICES = "critical_services"
    ENHANCED_SERVICES = "enhanced_services"
    OPTIONAL_SERVICES = "optional_services"
    HEALTH_MONITORING = "health_monitoring"
    COMPLETED = "completed"

class ServiceInitializationError(Exception):
    """Exception raised when service initialization fails"""
    
    def __init__(self, service_name: str, message: str, original_error: Optional[Exception] = None):
        self.service_name = service_name
        self.original_error = original_error
        super().__init__(f"Failed to initialize {service_name}: {message}")

class StartupManager:
    """Manages the application startup process with robust error handling"""
    
    def __init__(self, config_manager, app_services: Dict[str, Any]):
        self.config_manager = config_manager
        self.app_services = app_services
        self.service_registry = ServiceRegistry()
        self.operational_mode_manager = OperationalModeManager(self.service_registry)
        self.startup_validator = StartupValidator(config_manager)
        
        # Enhanced monitoring systems
        self.health_monitor = HealthMonitor(config_manager)
        self.circuit_breaker_manager = CircuitBreakerManager(config_manager)
        self.service_mock_manager = ServiceMockManager()
        
        # Startup state
        self.current_phase = StartupPhase.VALIDATION
        self.startup_start_time = None
        self.startup_errors = []
        self.startup_warnings = []
        
        # Service initialization callbacks
        self.service_initializers = {}
        self.service_cleanup_handlers = {}
        
        # Health monitoring
        self.health_monitor_task = None
        self.shutdown_event = asyncio.Event()
    
    def register_service_initializer(self, service_name: str, initializer: Callable, 
                                   criticality: ServiceCriticality = ServiceCriticality.IMPORTANT,
                                   dependencies: Optional[List[str]] = None,
                                   cleanup_handler: Optional[Callable] = None):
        """Register a service initializer function"""
        self.service_initializers[service_name] = {
            'initializer': initializer,
            'criticality': criticality,
            'dependencies': dependencies or [],
            'cleanup_handler': cleanup_handler
        }
        
        if cleanup_handler:
            self.service_cleanup_handlers[service_name] = cleanup_handler
        
        logger.debug(f"Registered service initializer for {service_name}")
    
    async def startup(self) -> bool:
        """Execute the complete startup sequence"""
        self.startup_start_time = time.time()
        logger.info("Starting application startup sequence...")
        
        try:
            # Phase 1: Validation
            if not await self._phase_validation():
                return False
            
            # Phase 2: Service Discovery
            if not await self._phase_service_discovery():
                return False
            
            # Phase 3: Initialize Critical Services
            if not await self._phase_initialize_critical_services():
                return False
            
            # Phase 4: Initialize Important Services
            await self._phase_initialize_enhanced_services()
            
            # Phase 5: Initialize Optional Services
            await self._phase_initialize_optional_services()
            
            # Phase 6: Start Health Monitoring
            await self._phase_start_health_monitoring()
            
            # Start continuous monitoring
            await self._start_continuous_monitoring()
            
            # Determine operational mode
            self.operational_mode_manager.determine_operational_mode()
            
            self.current_phase = StartupPhase.COMPLETED
            startup_duration = time.time() - self.startup_start_time
            
            logger.info(
                f"Startup completed successfully in {startup_duration:.2f}s. "
                f"Operational mode: {self.operational_mode_manager.current_mode.value}"
            )
            
            return True
            
        except Exception as e:
            logger.error(f"Startup failed during {self.current_phase.value}: {e}")
            self.startup_errors.append(f"Startup failure: {e}")
            await self._emergency_cleanup()
            return False
    
    async def _phase_validation(self) -> bool:
        """Phase 1: Validate configuration and basic requirements"""
        self.current_phase = StartupPhase.VALIDATION
        logger.info("Phase 1: Validating startup requirements...")
        
        try:
            validation_results = await self.startup_validator.validate_startup_requirements()
            
            can_start, message = self.startup_validator.can_start_application(validation_results)
            
            if not can_start:
                logger.error(f"Startup validation failed: {message}")
                self.startup_errors.append(message)
                return False
            
            if validation_results['warnings']:
                self.startup_warnings.extend(validation_results['warnings'])
                logger.warning(f"Startup validation completed with warnings: {validation_results['warnings']}")
            
            logger.info("Phase 1 completed: Validation successful")
            return True
            
        except Exception as e:
            logger.error(f"Validation phase failed: {e}")
            self.startup_errors.append(f"Validation error: {e}")
            return False
    
    async def _phase_service_discovery(self) -> bool:
        """Phase 2: Discover and register available services"""
        self.current_phase = StartupPhase.SERVICE_DISCOVERY
        logger.info("Phase 2: Discovering services...")
        
        try:
            # Register all configured services
            for service_name, config in self.service_initializers.items():
                self.service_registry.register_service(
                    service_name,
                    instance=None,  # Instance will be set during initialization
                    criticality=config['criticality'],
                    dependencies=config['dependencies']
                )
                logger.debug(f"Registered service: {service_name}")
            
            # Skip dependency validation in discovery phase - services haven't been initialized yet
            # Dependency validation will happen during actual initialization in subsequent phases
            logger.info(f"Phase 2 completed: Discovered {len(self.service_initializers)} services")
            logger.debug("Dependency validation will occur during service initialization phases")
            return True
            
        except Exception as e:
            logger.error(f"Service discovery phase failed: {e}")
            self.startup_errors.append(f"Service discovery error: {e}")
            return False
    
    async def _phase_initialize_critical_services(self) -> bool:
        """Phase 3: Initialize critical services (must succeed)"""
        self.current_phase = StartupPhase.CRITICAL_SERVICES
        logger.info("Phase 3: Initializing critical services...")
        
        critical_services = [
            name for name, config in self.service_initializers.items()
            if config['criticality'] == ServiceCriticality.CRITICAL
        ]
        
        if not critical_services:
            logger.info("Phase 3 completed: No critical services to initialize")
            return True
        
        try:
            # Initialize critical services in dependency order
            ordered_services = self.service_registry.get_initialization_order(critical_services)
            
            for service_name in ordered_services:
                success = await self._initialize_service_with_retry(
                    service_name, 
                    max_retries=3, 
                    retry_delay=2.0
                )
                
                if not success:
                    error_msg = f"Critical service {service_name} failed to initialize"
                    logger.error(error_msg)
                    self.startup_errors.append(error_msg)
                    return False
            
            logger.info(f"Phase 3 completed: Initialized {len(ordered_services)} critical services")
            return True
            
        except Exception as e:
            logger.error(f"Critical services initialization failed: {e}")
            self.startup_errors.append(f"Critical services error: {e}")
            return False
    
    async def _phase_initialize_enhanced_services(self):
        """Phase 4: Initialize important services (failures are tolerated)"""
        self.current_phase = StartupPhase.ENHANCED_SERVICES
        logger.info("Phase 4: Initializing enhanced services...")
        
        enhanced_services = [
            name for name, config in self.service_initializers.items()
            if config['criticality'] == ServiceCriticality.IMPORTANT
        ]
        
        if not enhanced_services:
            logger.info("Phase 4 completed: No important services to initialize")
            return
        
        try:
            # Initialize important services in dependency order
            ordered_services = self.service_registry.get_initialization_order(enhanced_services)
            
            for service_name in ordered_services:
                success = await self._initialize_service_with_retry(
                    service_name, 
                    max_retries=2, 
                    retry_delay=1.0
                )
                
                if not success:
                    warning_msg = f"Important service {service_name} failed to initialize"
                    logger.warning(warning_msg)
                    self.startup_warnings.append(warning_msg)
            
            successful_services = len([s for s in ordered_services 
                                     if self.service_registry.is_service_available(s)])
            
            logger.info(f"Phase 4 completed: Initialized {successful_services}/{len(ordered_services)} important services")
            
        except Exception as e:
            logger.warning(f"Important services initialization had errors: {e}")
            self.startup_warnings.append(f"Important services warning: {e}")
    
    async def _phase_initialize_optional_services(self):
        """Phase 5: Initialize optional services (failures are ignored)"""
        self.current_phase = StartupPhase.OPTIONAL_SERVICES
        logger.info("Phase 5: Initializing optional services...")
        
        optional_services = [
            name for name, config in self.service_initializers.items()
            if config['criticality'] == ServiceCriticality.OPTIONAL
        ]
        
        if not optional_services:
            logger.info("Phase 5 completed: No optional services to initialize")
            return
        
        try:
            # Initialize optional services concurrently (no dependency ordering)
            tasks = [
                self._initialize_service_with_retry(service_name, max_retries=1, retry_delay=0.5)
                for service_name in optional_services
            ]
            
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            successful_services = sum(1 for result in results if result is True)
            
            logger.info(f"Phase 5 completed: Initialized {successful_services}/{len(optional_services)} optional services")
            
        except Exception as e:
            logger.info(f"Optional services initialization completed with some failures: {e}")
    
    async def _phase_start_health_monitoring(self):
        """Phase 6: Start health monitoring for all services"""
        self.current_phase = StartupPhase.HEALTH_MONITORING
        logger.info("Phase 6: Starting health monitoring...")
        
        try:
            # Check if we should enable service mocks for development
            if self.config_manager.settings.get('environment') == "development":
                await self._check_and_enable_mocks()
            
            # Start health monitoring task
            self.health_monitor_task = asyncio.create_task(self._health_monitor_loop())
            
            # Initial health check
            await self.service_registry.perform_all_health_checks()
            
            # Initialize health monitor with current services
            await self.health_monitor.initialize(self.service_registry)
            
            logger.info("Phase 6 completed: Health monitoring started")
            
        except Exception as e:
            logger.warning(f"Health monitoring startup had issues: {e}")
            self.startup_warnings.append(f"Health monitoring warning: {e}")
    
    async def _initialize_service_with_retry(self, service_name: str, max_retries: int = 3, 
                                           retry_delay: float = 1.0) -> bool:
        """Initialize a service with retry logic"""
        config = self.service_initializers[service_name]
        initializer = config['initializer']
        
        for attempt in range(max_retries + 1):
            try:
                logger.debug(f"Initializing {service_name} (attempt {attempt + 1}/{max_retries + 1})")
                
                # Check dependencies are available
                for dep in config['dependencies']:
                    if not self.service_registry.is_service_available(dep):
                        raise ServiceInitializationError(
                            service_name, 
                            f"Dependency {dep} is not available"
                        )
                
                # Initialize the service
                service_instance = await initializer()
                
                # Store service instance
                self.app_services[service_name] = service_instance
                
                # Update service registry with the actual instance
                if service_name in self.service_registry.services:
                    self.service_registry.services[service_name].instance = service_instance
                
                # Update service status
                self.service_registry.update_service_status(service_name, ServiceStatus.HEALTHY)
                
                logger.info(f"Successfully initialized {service_name}")
                return True
                
            except Exception as e:
                logger.warning(f"Failed to initialize {service_name} (attempt {attempt + 1}): {e}")
                
                # Update service status
                self.service_registry.update_service_status(service_name, ServiceStatus.FAILED)
                
                if attempt < max_retries:
                    logger.info(f"Retrying {service_name} initialization in {retry_delay}s...")
                    await asyncio.sleep(retry_delay)
                else:
                    logger.error(f"Failed to initialize {service_name} after {max_retries + 1} attempts")
                    return False
        
        return False
    
    async def _health_monitor_loop(self):
        """Continuous health monitoring loop"""
        logger.info("Health monitoring loop started")
        
        while not self.shutdown_event.is_set():
            try:
                # Check health of all services
                await self.service_registry.perform_all_health_checks()
                
                # Update health monitoring
                await self.health_monitor.start_monitoring()
                
                # Update operational mode based on service health
                old_mode = self.operational_mode_manager.current_mode
                self.operational_mode_manager.determine_operational_mode()
                new_mode = self.operational_mode_manager.current_mode
                
                if old_mode != new_mode:
                    logger.info(f"Operational mode changed from {old_mode.value} to {new_mode.value}")
                
                # Wait before next check
                await asyncio.sleep(30)  # Check every 30 seconds
                
            except asyncio.CancelledError:
                logger.info("Health monitoring loop cancelled")
                break
            except Exception as e:
                logger.error(f"Health monitoring error: {e}")
                await asyncio.sleep(10)  # Shorter delay on error
    
    async def shutdown(self):
        """Graceful shutdown of all services"""
        logger.info("Starting graceful shutdown...")
        
        # Signal shutdown
        self.shutdown_event.set()
        
        # Stop health monitoring
        if self.health_monitor_task:
            self.health_monitor_task.cancel()
            try:
                await self.health_monitor_task
            except asyncio.CancelledError:
                pass
        
        # Stop health monitor
        await self.health_monitor.stop_monitoring()
        
        # Disable service mocks
        self.service_mock_manager.disable_mocks()
        
        # Shutdown services in reverse dependency order
        await self._shutdown_all_services()
        
        logger.info("Graceful shutdown completed")
    
    async def _shutdown_all_services(self):
        """Shutdown all services in reverse dependency order"""
        try:
            # Get all initialized services
            initialized_services = [
                name for name in self.service_initializers.keys()
                if self.service_registry.is_service_available(name)
            ]
            
            # Shutdown in reverse dependency order
            shutdown_order = list(reversed(
                self.service_registry.get_initialization_order(initialized_services)
            ))
            
            for service_name in shutdown_order:
                try:
                    cleanup_handler = self.service_cleanup_handlers.get(service_name)
                    if cleanup_handler:
                        logger.debug(f"Shutting down {service_name}")
                        await cleanup_handler(self.app_services.get(service_name))
                    
                    # Update service status
                    self.service_registry.update_service_status(service_name, ServiceStatus.STOPPED)
                    
                except Exception as e:
                    logger.error(f"Error shutting down {service_name}: {e}")
            
            logger.info(f"Shutdown completed for {len(shutdown_order)} services")
            
        except Exception as e:
            logger.error(f"Service shutdown error: {e}")
    
    async def _emergency_cleanup(self):
        """Emergency cleanup when startup fails"""
        logger.warning("Performing emergency cleanup...")
        
        try:
            # Stop health monitor
            await self.health_monitor.stop_monitoring()
            
            # Disable service mocks
            self.service_mock_manager.disable_mocks()
            
            await self._shutdown_all_services()
        except Exception as e:
            logger.error(f"Emergency cleanup error: {e}")
    
    async def _start_continuous_monitoring(self):
        """Start continuous service monitoring"""
        try:
            await self.health_monitor.start_monitoring()
            logger.info("Continuous health monitoring started")
        except Exception as e:
            logger.warning(f"Could not start health monitoring: {e}")
    
    async def _check_and_enable_mocks(self):
        """Check if service mocks should be enabled for development"""
        if self.config_manager.settings.get('environment') != "development":
            return
        
        # Check which services are failing
        failing_services = []
        critical_services = ["database", "redis", "vector_db", "openrouter"]
        
        for service_name in critical_services:
            try:
                result = await self.health_monitor.check_service_health(service_name)
                if result.status.value == "unhealthy":
                    failing_services.append(service_name)
            except Exception:
                failing_services.append(service_name)
        
        if failing_services:
            logger.info(f"Enabling service mocks for: {failing_services}")
            self.service_mock_manager.enable_mocks()
            
            # Populate mock data
            await self.service_mock_manager.populate_mock_data()
    
    def get_startup_summary(self) -> Dict[str, Any]:
        """Get a summary of the startup process"""
        duration = time.time() - self.startup_start_time if self.startup_start_time else 0
        
        return {
            'phase': self.current_phase.value,
            'duration': duration,
            'operational_mode': self.operational_mode_manager.current_mode.value,
            'services': self.service_registry.get_service_statistics(),
            'errors': self.startup_errors,
            'warnings': self.startup_warnings
        }
    
    @asynccontextmanager
    async def lifespan_context(self, app):
        """FastAPI lifespan context manager"""
        try:
            # Startup
            startup_success = await self.startup()
            
            if not startup_success:
                raise RuntimeError("Application startup failed")
            
            # Store startup manager in app state
            app.state.startup_manager = self
            app.state.service_registry = self.service_registry
            app.state.operational_mode_manager = self.operational_mode_manager
            
            yield
            
        finally:
            # Shutdown
            await self.shutdown()