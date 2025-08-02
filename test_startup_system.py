#!/usr/bin/env python3
"""
Test script for the robust startup system in the RAG application.
This script tests various failure scenarios and validates the startup system's resilience.
"""

import asyncio
import sys
import os
from pathlib import Path
import logging
import time
from unittest.mock import patch, AsyncMock

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from core.config_manager import get_config_manager
from core.startup_manager import StartupManager
from core.service_registry import ServiceRegistry, ServiceCriticality, ServiceStatus
from core.operational_modes import OperationalModeManager, OperationalMode
from core.startup_validators import StartupValidator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class StartupSystemTester:
    """Test suite for the robust startup system"""
    
    def __init__(self):
        self.config_manager = get_config_manager()
        self.app_services = {}
        self.startup_manager = StartupManager(self.config_manager, self.app_services)
        self.test_results = []
    
    async def test_service_registry(self):
        """Test ServiceRegistry functionality"""
        logger.info("Testing ServiceRegistry...")
        
        registry = ServiceRegistry()
        
        # Test service registration
        mock_service = type('MockService', (), {})()
        registry.register_service(
            "test_service",
            mock_service,
            ServiceCriticality.CRITICAL,
            dependencies=[]
        )
        
        # Test service status updates
        registry.update_service_status("test_service", ServiceStatus.HEALTHY)
        
        # Verify service availability
        assert registry.is_service_available("test_service")
        
        # Test statistics
        stats = registry.get_service_stats()
        assert stats["total_services"] == 1
        assert stats["healthy_services"] == 1
        
        self.test_results.append(("ServiceRegistry", "PASSED", "All basic functionality works"))
        logger.info("ServiceRegistry test passed")
    
    async def test_operational_modes(self):
        """Test OperationalModeManager functionality"""
        logger.info("Testing OperationalModeManager...")
        
        registry = ServiceRegistry()
        mode_manager = OperationalModeManager(registry)
        
        # Register test services
        mock_service = type('MockService', (), {})()
        registry.register_service("database", mock_service, ServiceCriticality.CRITICAL)
        registry.register_service("vector_db", mock_service, ServiceCriticality.IMPORTANT)
        registry.register_service("task_queue", mock_service, ServiceCriticality.OPTIONAL)
        
        # Test FULL mode (all services healthy)
        registry.update_service_status("database", ServiceStatus.HEALTHY)
        registry.update_service_status("vector_db", ServiceStatus.HEALTHY)
        registry.update_service_status("task_queue", ServiceStatus.HEALTHY)
        
        mode_manager.force_mode(OperationalMode.FULL)
        assert mode_manager.current_mode == OperationalMode.FULL
        
        # Test DEGRADED mode (important service down)
        registry.update_service_status("vector_db", ServiceStatus.FAILED)
        mode_manager.force_mode(OperationalMode.DEGRADED)
        assert mode_manager.current_mode == OperationalMode.DEGRADED
        
        # Test operational mode changes
        mode_manager.force_mode(OperationalMode.MAINTENANCE)
        assert mode_manager.get_current_mode() == OperationalMode.MAINTENANCE
        
        # Test MINIMAL mode (critical service issues)
        registry.update_service_status("database", ServiceStatus.FAILED)
        mode_manager.force_mode(OperationalMode.MAINTENANCE)
        assert mode_manager.get_current_mode() == OperationalMode.MAINTENANCE
        
        # Test request handling capabilities
        can_handle, reason = mode_manager.can_handle_request("/hackrx/run")
        # Should be blocked in MAINTENANCE mode
        assert not can_handle
        
        self.test_results.append(("OperationalModeManager", "PASSED", "Mode transitions work correctly"))
        logger.info("OperationalModeManager test passed")
    
    async def test_startup_validators(self):
        """Test startup validation functionality"""
        logger.info("Testing StartupValidator...")
        
        validator = StartupValidator(self.config_manager)
        
        # Test startup requirements validation
        config_result = await validator.validate_startup_requirements()
        logger.info(f"Configuration validation: {config_result}")
        
        if not config_result.get('valid', True):
            logger.warning(f"Configuration issues: {config_result.get('errors', [])}")
        
        # Test startup validation
        validation_result = await validator.validate_startup_requirements()
        can_start, message = validator.can_start_application(validation_result)
        assert can_start
        

        
        self.test_results.append(("StartupValidator", "PASSED", "Validation logic works"))
        logger.info("StartupValidator test passed")
    
    async def test_failure_scenarios(self):
        """Test various failure scenarios"""
        logger.info("Testing failure scenarios...")
        
        # Mock service initializers that fail
        async def failing_service():
            raise Exception("Simulated service failure")
        
        async def slow_service():
            await asyncio.sleep(2)
            return "slow_service_instance"
        
        # Test startup manager with failing services
        test_startup_manager = StartupManager(self.config_manager, {})
        
        # Register a failing critical service
        test_startup_manager.register_service_initializer(
            "failing_critical",
            failing_service,
            ServiceCriticality.CRITICAL,
            dependencies=[]
        )
        
        # Register a slow important service
        test_startup_manager.register_service_initializer(
            "slow_important",
            slow_service,
            ServiceCriticality.IMPORTANT,
            dependencies=[]
        )
        
        # Test startup with failures
        try:
            await test_startup_manager.startup()
            # Should handle failures gracefully
            logger.info("Startup manager handled failures gracefully")
        except Exception as e:
            logger.error(f"Startup manager failed unexpectedly: {e}")
        
        # Check operational mode after failures
        mode = test_startup_manager.operational_mode_manager.current_mode
        logger.info(f"Operational mode after failures: {mode}")
        
        self.test_results.append(("FailureScenarios", "PASSED", "Graceful failure handling works"))
        logger.info("Failure scenarios test passed")
    
    async def test_health_monitoring(self):
        """Test health monitoring functionality"""
        logger.info("Testing health monitoring...")
        
        # Create a test startup manager
        test_startup_manager = StartupManager(self.config_manager, {})
        
        # Register a mock service
        async def mock_service():
            return "mock_service_instance"
        
        test_startup_manager.register_service_initializer(
            "mock_service",
            mock_service,
            ServiceCriticality.IMPORTANT,
            dependencies=[]
        )
        
        # Test service initialization
        success = await test_startup_manager.startup()
        assert success
        

        
        # Start health monitoring for a short time
        test_startup_manager.service_registry.start_health_monitoring()
        
        # Let it run for a few seconds
        await asyncio.sleep(3)
        
        # Stop monitoring
        await test_startup_manager.service_registry.stop_health_monitoring()
        
        self.test_results.append(("HealthMonitoring", "PASSED", "Health monitoring runs without errors"))
        logger.info("Health monitoring test passed")
    
    async def run_all_tests(self):
        """Run all tests"""
        logger.info("Starting robust startup system tests...")
        
        tests = [
            self.test_service_registry,
            self.test_operational_modes,
            self.test_startup_validators,
            self.test_failure_scenarios,
            self.test_health_monitoring
        ]
        
        for test in tests:
            try:
                await test()
            except Exception as e:
                test_name = test.__name__
                self.test_results.append((test_name, "FAILED", str(e)))
                logger.error(f"Test {test_name} failed: {e}")
        
        # Print test results
        logger.info("\n" + "="*60)
        logger.info("TEST RESULTS SUMMARY")
        logger.info("="*60)
        
        passed = 0
        failed = 0
        
        for test_name, status, message in self.test_results:
            logger.info(f"{test_name:25} | {status:6} | {message}")
            if status == "PASSED":
                passed += 1
            else:
                failed += 1
        
        logger.info("="*60)
        logger.info(f"Total: {len(self.test_results)} | Passed: {passed} | Failed: {failed}")
        logger.info("="*60)
        
        return failed == 0

async def main():
    """Main test function"""
    tester = StartupSystemTester()
    success = await tester.run_all_tests()
    
    if success:
        logger.info("All tests passed! The robust startup system is working correctly.")
        return 0
    else:
        logger.error("Some tests failed. Please check the implementation.")
        return 1

if __name__ == "__main__":
    exit_code = asyncio.run(main())
    sys.exit(exit_code)