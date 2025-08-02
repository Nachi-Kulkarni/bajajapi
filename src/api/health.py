from fastapi import APIRouter, Depends, HTTPException
from typing import Dict, Any, Optional
import asyncio
import logging

from src.core.health_monitor import get_health_monitor, HealthMonitor
from src.core.circuit_breaker import get_circuit_breaker_manager
from src.core.operational_modes import get_operational_mode_manager
from src.config.manager import get_config_manager

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/health", tags=["health"])

@router.get("/")
async def health_check(
    detailed: bool = False,
    config_manager=Depends(get_config_manager),
    health_monitor=Depends(get_health_monitor)
) -> Dict[str, Any]:
    """
    Basic health check endpoint
    
    Args:
        detailed: Include detailed service information
    """
    try:
        if detailed:
            return await get_detailed_health()
        else:
            # Quick health check
            health_summary = health_monitor.get_health_summary()
            overall_status = health_summary.get("overall_status", "unknown")
            
            if overall_status == "healthy":
                return {"status": "healthy", "timestamp": health_summary["timestamp"]}
            elif overall_status == "degraded":
                return {"status": "degraded", "timestamp": health_summary["timestamp"]}
            else:
                raise HTTPException(status_code=503, detail="Service unhealthy")
                
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        raise HTTPException(status_code=503, detail=str(e))

@router.get("/detailed")
async def get_detailed_health() -> Dict[str, Any]:
    """Get detailed health information for all services"""
    try:
        config_manager = get_config_manager()
        health_monitor = get_health_monitor(config_manager)
        circuit_breaker_manager = get_circuit_breaker_manager(config_manager)
        mode_manager = get_operational_mode_manager()
        
        # Get health summary
        health_summary = health_monitor.get_health_summary()
        
        # Get circuit breaker states
        circuit_states = circuit_breaker_manager.get_all_states()
        
        # Get current operational mode
        current_mode = mode_manager.get_current_mode()
        mode_capabilities = mode_manager.get_mode_capabilities(current_mode)
        
        return {
            "system": {
                "status": health_summary["overall_status"],
                "timestamp": health_summary["timestamp"],
                "operational_mode": current_mode.value,
                "mode_capabilities": {
                    "enabled_endpoints": list(mode_capabilities.enabled_endpoints),
                    "required_services": list(mode_capabilities.required_services),
                    "optional_services": list(mode_capabilities.optional_services),
                    "feature_flags": dict(mode_capabilities.feature_flags),
                    "performance_limits": dict(mode_capabilities.performance_limits)
                }
            },
            "services": health_summary["services"],
            "circuit_breakers": circuit_states,
            "metadata": {
                "version": "1.0.0",
                "environment": config_manager.settings.environment
            }
        }
        
    except Exception as e:
        logger.error(f"Detailed health check failed: {e}")
        raise HTTPException(status_code=503, detail=str(e))

@router.get("/services/{service_name}")
async def get_service_health(service_name: str) -> Dict[str, Any]:
    """Get health information for a specific service"""
    try:
        config_manager = get_config_manager()
        health_monitor = get_health_monitor(config_manager)
        
        # Validate service name
        valid_services = ["database", "redis", "openrouter", "ollama", "vector_db"]
        if service_name not in valid_services:
            raise HTTPException(
                status_code=404,
                detail=f"Invalid service name. Valid services: {valid_services}"
            )
        
        # Get service health
        result = await health_monitor.check_service_health(service_name)
        
        return {
            "service": service_name,
            "status": result.status.value,
            "response_time": result.response_time,
            "last_check": result.last_check.isoformat(),
            "error_message": result.error_message,
            "details": result.details
        }
        
    except Exception as e:
        logger.error(f"Service health check failed for {service_name}: {e}")
        raise HTTPException(status_code=503, detail=str(e))

@router.post("/services/{service_name}/reset")
async def reset_service_health(service_name: str) -> Dict[str, Any]:
    """Manually reset health status for a service"""
    try:
        config_manager = get_config_manager()
        circuit_breaker_manager = get_circuit_breaker_manager(config_manager)
        
        # Reset circuit breaker
        circuit_breaker_manager.reset_circuit_breaker(service_name)
        
        # Force health check
        health_monitor = get_health_monitor(config_manager)
        result = await health_monitor.check_service_health(service_name)
        
        return {
            "service": service_name,
            "status": "reset_completed",
            "new_status": result.status.value,
            "message": f"Circuit breaker for {service_name} has been reset"
        }
        
    except Exception as e:
        logger.error(f"Failed to reset service {service_name}: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/startup")
async def get_startup_status() -> Dict[str, Any]:
    """Get startup status and validation results"""
    try:
        from src.core.startup_validators import StartupValidator
        
        config_manager = get_config_manager()
        validator = StartupValidator(config_manager)
        
        # Run validation
        is_valid = await validator.validate()
        
        return {
            "startup_valid": is_valid,
            "errors": validator.errors,
            "warnings": validator.warnings,
            "critical_checks": validator.critical_checks,
            "validation_results": validator.validation_results
        }
        
    except Exception as e:
        logger.error(f"Startup status check failed: {e}")
        raise HTTPException(status_code=503, detail=str(e))

@router.get("/readiness")
async def readiness_check() -> Dict[str, Any]:
    """Kubernetes-style readiness check"""
    try:
        config_manager = get_config_manager()
        health_monitor = get_health_monitor(config_manager)
        mode_manager = get_operational_mode_manager()
        
        # Check all services
        service_results = await health_monitor.check_all_services()
        
        # Check if system is ready to serve requests
        current_mode = mode_manager.get_current_mode()
        ready = current_mode.value in ["full", "degraded"]
        
        # Collect unhealthy services
        unhealthy_services = [
            name for name, result in service_results.items()
            if result.status.value == "unhealthy"
        ]
        
        response = {
            "ready": ready,
            "mode": current_mode.value,
            "unhealthy_services": unhealthy_services,
            "timestamp": service_results["database"].last_check.isoformat()
        }
        
        if ready:
            return response
        else:
            raise HTTPException(status_code=503, detail=response)
            
    except Exception as e:
        logger.error(f"Readiness check failed: {e}")
        raise HTTPException(status_code=503, detail=str(e))

@router.get("/liveness")
async def liveness_check() -> Dict[str, str]:
    """Kubernetes-style liveness check"""
    return {"status": "alive", "timestamp": "2024-01-01T00:00:00Z"}

@router.websocket("/health/stream")
async def health_stream(websocket):
    """WebSocket endpoint for real-time health updates"""
    try:
        config_manager = get_config_manager()
        health_monitor = get_health_monitor(config_manager)
        
        await websocket.accept()
        
        while True:
            try:
                # Get health summary
                health_summary = health_monitor.get_health_summary()
                await websocket.send_json(health_summary)
                
                # Wait before next update
                await asyncio.sleep(10)
                
            except Exception as e:
                logger.error(f"Health stream error: {e}")
                break
                
    except Exception as e:
        logger.error(f"WebSocket health stream failed: {e}")
        if websocket.client_state.CONNECTED:
            await websocket.close()