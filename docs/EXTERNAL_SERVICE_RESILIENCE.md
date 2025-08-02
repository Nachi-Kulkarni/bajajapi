# External Service Dependency Management

This document describes the comprehensive external service dependency management system that provides resilience against service failures, network issues, and misconfigurations.

## Overview

The system provides multiple layers of protection against external service dependencies:

1. **Enhanced Configuration Validation** - DNS resolution, SSL certificates, port accessibility
2. **Circuit Breaker Pattern** - Prevents cascading failures
3. **Service Health Monitoring** - Real-time service status tracking
4. **Graceful Degradation** - Automatic mode transitions based on service availability
5. **Development Mode Mocking** - In-memory fallbacks for development
6. **Comprehensive Health Endpoints** - Kubernetes-style health checks

## Architecture Components

### 1. Circuit Breaker System

Located in `src/core/circuit_breaker.py`, this implements the circuit breaker pattern for external services:

- **CircuitBreaker**: Individual circuit breaker for each service
- **CircuitBreakerManager**: Manages multiple circuit breakers
- **Configurable thresholds**: Failure counts, recovery timeouts, retry limits

#### Configuration Example:

```yaml
external_services:
  circuit_breakers:
    database:
      failure_threshold: 3
      recovery_timeout: 30
      timeout: 10
      max_retries: 2
    redis:
      failure_threshold: 3
      recovery_timeout: 15
      timeout: 5
      max_retries: 1
```

### 2. Health Monitoring System

Located in `src/core/health_monitor.py`, provides comprehensive health checking:

- **Service-specific health checks** for each external service
- **Real-time monitoring** with configurable intervals
- **Detailed health reporting** with response times and error messages
- **Automatic failover detection**

#### Services Monitored:
- PostgreSQL/SQLite databases
- Redis (including vector database backend)
- OpenRouter API
- Ollama API
- Vector database systems

### 3. Service Mocking System

Located in `src/core/service_mocks.py`, provides development mode fallbacks:

- **DatabaseMock**: SQLite-based database fallback
- **RedisMock**: In-memory Redis replacement
- **VectorDBMock**: In-memory vector database
- **OpenRouterMock**: Mock API responses

Automatically enabled in development mode when services are unavailable.

### 4. Enhanced Configuration Validation

Located in `src/core/startup_validators.py`, now includes:

- **DNS resolution checks** for all hostnames
- **SSL certificate validation** for HTTPS endpoints
- **Port accessibility testing** before startup
- **Fallback configuration validation**

## Health Check Endpoints

### Basic Health Check
```
GET /health/
GET /health/?detailed=true
```

### Detailed Health Information
```
GET /health/detailed
```

### Service-specific Health
```
GET /health/services/{service_name}
```

### Kubernetes-style Checks
```
GET /health/readiness  # Application ready to serve requests
GET /health/liveness   # Application is alive
```

### Startup Status
```
GET /health/startup    # Startup validation results
```

## Operational Modes

The system automatically transitions between operational modes based on service availability:

- **FULL**: All services available
- **DEGRADED**: Some services unavailable, core functionality maintained
- **MINIMAL**: Only essential services available
- **EMERGENCY**: Minimal functionality for critical operations
- **MAINTENANCE**: System in maintenance mode

## Configuration

### Production Configuration

Add to `config/production.yaml`:

```yaml
external_services:
  circuit_breakers:
    database:
      failure_threshold: 3
      recovery_timeout: 30
      timeout: 10
      max_retries: 2
    
    redis:
      failure_threshold: 3
      recovery_timeout: 15
      timeout: 5
      max_retries: 1
    
    openrouter:
      failure_threshold: 5
      recovery_timeout: 60
      timeout: 30
      max_retries: 3
      
    ollama:
      failure_threshold: 3
      recovery_timeout: 30
      timeout: 15
      max_retries: 2
  
  health_checks:
    enabled: true
    interval: 30
    timeout: 10
    max_failures: 3
    
  fallbacks:
    database:
      sqlite_path: "./storage/fallback.db"
    
    redis:
      memory_cache: true
      ttl: 300
      
    vector_db:
      faiss_fallback: true
      storage_path: "./storage/fallback_indices"
```

### Development Configuration

In development mode, service mocks are automatically enabled for unavailable services.

## Usage Examples

### Checking Service Health

```python
import asyncio
from src.core.health_monitor import get_health_monitor
from src.config.manager import get_config_manager

async def check_health():
    config_manager = get_config_manager()
    health_monitor = get_health_monitor(config_manager)
    
    # Check individual service
    db_health = await health_monitor.check_service_health("database")
    print(f"Database status: {db_health.status}")
    
    # Get full health summary
    summary = health_monitor.get_health_summary()
    print(f"Overall status: {summary['overall_status']}")
```

### Using Circuit Breakers

```python
from src.core.circuit_breaker import get_circuit_breaker_manager

async def safe_api_call():
    config_manager = get_config_manager()
    circuit_manager = get_circuit_breaker_manager(config_manager)
    
    async def make_api_call():
        # Your actual API call here
        return await some_external_api()
    
    # Use circuit breaker protection
    result = await circuit_manager.call_with_circuit_breaker(
        "openrouter", make_api_call
    )
    return result
```

### Monitoring Mode Changes

```python
from src.core.operational_modes import get_operational_mode_manager

mode_manager = get_operational_mode_manager()
current_mode = mode_manager.get_current_mode()

# Check if feature is available
if mode_manager.is_endpoint_enabled("/api/search"):
    # Proceed with search
    pass
```

## Monitoring and Alerting

### Health Check Integration

The system integrates with monitoring tools through:

- **Prometheus metrics** (extensible)
- **Health check endpoints** for load balancers
- **Circuit breaker state endpoints**
- **Operational mode change events**

### Log Monitoring

Monitor these log patterns:
- `Circuit breaker {service} opened` - Service failure detected
- `Operational mode changed to {mode}` - System degradation
- `Service mock enabled for {service}` - Development fallback activated

## Troubleshooting

### Common Issues

1. **Service Unavailable**
   - Check health endpoints: `GET /health/services/{service_name}`
   - Review circuit breaker state: `GET /health/detailed`
   - Verify configuration and network connectivity

2. **DNS Resolution Failures**
   - Check hostname spelling in configuration
   - Verify DNS server configuration
   - Use IP addresses as fallback

3. **SSL Certificate Issues**
   - Verify certificate validity
   - Check system CA certificates
   - Use `ssl_no_verify` for development (not recommended for production)

### Debug Mode

Enable debug logging:

```yaml
logging:
  level: DEBUG
  log_external_service_calls: true
```

### Manual Service Reset

Reset circuit breakers and health checks:

```bash
# Reset specific service
curl -X POST http://localhost:8000/health/services/redis/reset

# Reset all services
curl -X POST http://localhost:8000/health/reset-all
```

## Performance Impact

- **Health checks**: ~10-50ms per service
- **Circuit breaker overhead**: <1ms per call
- **Memory usage**: ~50MB for full monitoring stack
- **CPU usage**: <1% for continuous monitoring

## Migration Guide

### From Basic Configuration

1. Add `external_services` section to your configuration
2. Update health check endpoints in your monitoring
3. Review and test operational mode transitions
4. Enable development mocks for local development

### Testing Checklist

- [ ] All health endpoints return 200 OK
- [ ] Circuit breakers trigger correctly
- [ ] Mode transitions work as expected
- [ ] Development mocks activate automatically
- [ ] Service recovery is detected
- [ ] Fallback configurations work

## API Reference

See `src/api/health.py` for complete API documentation and endpoint specifications.