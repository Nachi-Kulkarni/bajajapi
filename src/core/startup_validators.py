import asyncio
import logging
import os
import socket
import sqlite3
import ssl
from typing import Dict, List, Optional, Any, Tuple
from urllib.parse import urlparse
from pathlib import Path
import aiohttp
import asyncpg
from redis.asyncio import Redis
import dns.resolver

logger = logging.getLogger(__name__)

class ValidationResult:
    """Result of a validation check"""
    
    def __init__(self, is_valid: bool, message: str, details: Optional[Dict[str, Any]] = None):
        self.is_valid = is_valid
        self.message = message
        self.details = details or {}
    
    def __bool__(self) -> bool:
        return self.is_valid
    
    def __str__(self) -> str:
        return f"ValidationResult(valid={self.is_valid}, message='{self.message}')"

class ConfigurationValidator:
    """Validates application configuration before startup"""
    
    def __init__(self, config_manager):
        self.config_manager = config_manager
        self.settings = config_manager.settings
    
    def validate_all_configuration(self) -> Dict[str, ValidationResult]:
        """Validate all configuration aspects"""
        results = {}
        
        # Core configuration
        results['api_config'] = self.validate_api_configuration()
        results['database_config'] = self.validate_database_configuration()
        results['redis_config'] = self.validate_redis_configuration()
        results['vector_db_config'] = self.validate_vector_db_configuration()
        results['file_paths'] = self.validate_file_paths()
        results['security_config'] = self.validate_security_configuration()
        results['performance_config'] = self.validate_performance_configuration()
        
        return results
    
    def validate_api_configuration(self) -> ValidationResult:
        """Validate API-related configuration"""
        try:
            # Check required API settings
            if not hasattr(self.settings, 'api_host') or not self.settings.api_host:
                return ValidationResult(False, "API host not configured")
            
            if not hasattr(self.settings, 'api_port') or not self.settings.api_port:
                return ValidationResult(False, "API port not configured")
            
            # Validate port range
            port = int(self.settings.api_port)
            if port < 1 or port > 65535:
                return ValidationResult(False, f"Invalid API port: {port}")
            
            # Check if port is available
            if not self._is_port_available(self.settings.api_host, port):
                return ValidationResult(False, f"Port {port} is already in use")
            
            # Validate CORS origins
            if hasattr(self.settings, 'cors_origins'):
                if not isinstance(self.settings.cors_origins, list):
                    return ValidationResult(False, "CORS origins must be a list")
            
            return ValidationResult(True, "API configuration is valid")
            
        except Exception as e:
            return ValidationResult(False, f"API configuration validation failed: {e}")
    
    def validate_database_configuration(self) -> ValidationResult:
        """Validate database configuration"""
        try:
            if not hasattr(self.settings, 'database_url') or not self.settings.database_url:
                return ValidationResult(False, "Database URL not configured")
            
            # Parse database URL
            try:
                parsed = urlparse(self.settings.database_url)
                
                # Support both PostgreSQL and SQLite
                if parsed.scheme == 'sqlite':
                    # SQLite validation - just check if path exists or can be created
                    db_path = parsed.path
                    if db_path.startswith('///'):
                        db_path = db_path[3:]  # Remove leading ///
                    
                    # Check if directory exists or can be created
                    db_dir = os.path.dirname(db_path) if os.path.dirname(db_path) else '.'
                    if not os.path.exists(db_dir):
                        try:
                            os.makedirs(db_dir, exist_ok=True)
                        except Exception as e:
                            return ValidationResult(False, f"Cannot create SQLite database directory: {e}")
                    
                    return ValidationResult(True, "SQLite database configuration is valid")
                
                elif parsed.scheme == 'postgresql':
                    # PostgreSQL validation
                    if not parsed.hostname:
                        return ValidationResult(False, "Database hostname not specified")
                    
                    if not parsed.port:
                        return ValidationResult(False, "Database port not specified")
                    
                    if not parsed.username:
                        return ValidationResult(False, "Database username not specified")
                    
                    if not parsed.path or parsed.path == '/':
                        return ValidationResult(False, "Database name not specified")
                    
                    # DNS resolution check
                    try:
                        dns.resolver.resolve(parsed.hostname)
                    except Exception:
                        return ValidationResult(False, f"Cannot resolve database hostname: {parsed.hostname}")
                    
                    # SSL certificate validation for SSL connections
                    if parsed.scheme in ['postgresql+ssl', 'postgresql+asyncpg']:
                        try:
                            context = ssl.create_default_context()
                            with socket.create_connection((parsed.hostname, parsed.port or 5432), timeout=5) as sock:
                                with context.wrap_socket(sock, server_hostname=parsed.hostname) as ssock:
                                    ssock.getpeercert()
                        except Exception:
                            return ValidationResult(False, f"Database SSL certificate validation failed for {parsed.hostname}")
                    
                    return ValidationResult(True, "PostgreSQL database configuration is valid")
                
                else:
                    return ValidationResult(False, f"Unsupported database scheme: {parsed.scheme}")
                
            except Exception as e:
                return ValidationResult(False, f"Invalid database URL format: {e}")
            
        except Exception as e:
            return ValidationResult(False, f"Database configuration validation failed: {e}")
    
    def validate_redis_configuration(self) -> ValidationResult:
        """Validate Redis configuration"""
        try:
            # Check environment - Redis is optional in development
            environment = getattr(self.settings, 'environment', 'development')
            
            # Check if Redis is required for distributed vector database
            vector_db_config = getattr(self.settings, 'vector_database', {})
            distributed_config = vector_db_config.get('distributed', {})
            is_redis_primary_backend = distributed_config.get('primary_backend') == 'redis'
            
            # Redis is mandatory if it's the primary vector database backend
            if not hasattr(self.settings, 'redis_url') or not self.settings.redis_url:
                if is_redis_primary_backend:
                    return ValidationResult(False, "Redis configuration required (primary vector database backend)")
                
                # In development mode, Redis is completely optional
                if environment == 'development':
                    return ValidationResult(True, "Redis not configured (optional in development)")
                
                return ValidationResult(True, "Redis not configured (optional)")
            
            # Parse Redis URL if provided
            try:
                parsed = urlparse(self.settings.redis_url)
                if parsed.scheme not in ['redis', 'rediss']:
                    return ValidationResult(False, f"Unsupported Redis scheme: {parsed.scheme}")
                
                if not parsed.hostname:
                    return ValidationResult(False, "Redis hostname not specified")
                
                # DNS resolution check
                try:
                    dns.resolver.resolve(parsed.hostname)
                except Exception:
                    return ValidationResult(False, f"Cannot resolve Redis hostname: {parsed.hostname}")
                
                # Check fallback configuration
                fallback_config = getattr(self.settings, 'external_services', {})
                redis_fallback = fallback_config.get('fallbacks', {}).get('redis', {})
                if redis_fallback.get('memory_cache'):
                    logger.info("Memory cache fallback enabled for Redis")
                
            except Exception as e:
                return ValidationResult(False, f"Invalid Redis URL format: {e}")
            
            return ValidationResult(True, "Redis configuration is valid")
            
        except Exception as e:
            return ValidationResult(False, f"Redis configuration validation failed: {e}")
    
    def validate_vector_db_configuration(self) -> ValidationResult:
        """Validate vector database configuration"""
        try:
            # Check environment for flexible validation
            environment = getattr(self.settings, 'environment', 'development')
            
            # Check if vector database is configured
            if not hasattr(self.settings, 'vector_database'):
                if environment == 'development':
                    return ValidationResult(True, "Vector database configuration missing (optional in development)")
                return ValidationResult(False, "Vector database configuration missing")
            
            vector_config = self.settings.vector_database
            
            # Check for distributed configuration
            distributed_config = vector_config.get('distributed', {})
            
            if distributed_config:
                # Validate distributed configuration
                primary_backend = distributed_config.get('primary_backend')
                if not primary_backend:
                    return ValidationResult(False, "Distributed vector database primary_backend not specified")
                
                valid_backends = ['faiss', 'chroma', 'redis']
                if primary_backend not in valid_backends:
                    return ValidationResult(False, f"Unsupported primary backend: {primary_backend}")
                
                # Validate dimension
                dimension = distributed_config.get('dimension')
                if not dimension or not isinstance(dimension, int) or dimension <= 0:
                    return ValidationResult(False, f"Invalid vector dimension in distributed config: {dimension}")
                
                # Validate Redis-specific configuration if Redis is primary (skip in development)
                if primary_backend == 'redis' and environment != 'development':
                    redis_config = distributed_config.get('redis', {})
                    if not redis_config.get('host'):
                        return ValidationResult(False, "Redis host not specified in distributed config")
                    
                    port = redis_config.get('port')
                    if not port or not isinstance(port, int) or port <= 0:
                        return ValidationResult(False, f"Invalid Redis port in distributed config: {port}")
                
                # Validate sharding configuration (relaxed in development)
                sharding_config = distributed_config.get('sharding', {})
                if sharding_config.get('enabled', True) and environment != 'development':
                    shard_count = sharding_config.get('shard_count', 4)
                    if not isinstance(shard_count, int) or shard_count <= 0:
                        return ValidationResult(False, f"Invalid shard count: {shard_count}")
                    
                    replication_factor = sharding_config.get('replication_factor', 2)
                    if not isinstance(replication_factor, int) or replication_factor <= 0:
                        return ValidationResult(False, f"Invalid replication factor: {replication_factor}")
                
            else:
                # Validate simple configuration
                if 'dimension' not in vector_config:
                    return ValidationResult(False, "Vector dimension not specified")
                
                dimension = vector_config['dimension']
                if not isinstance(dimension, int) or dimension <= 0:
                    return ValidationResult(False, f"Invalid vector dimension: {dimension}")
                
                # Validate vector store type if specified
                vector_type = vector_config.get('type', 'faiss')
                valid_types = ['faiss', 'chroma', 'redis', 'distributed']
                if vector_type not in valid_types:
                    return ValidationResult(False, f"Unsupported vector database type: {vector_type}")
                
                # Validate storage path for file-based stores
                if vector_type in ['faiss'] and 'storage_path' in vector_config:
                    storage_path = vector_config['storage_path']
                    storage_dir = os.path.dirname(storage_path) if os.path.dirname(storage_path) else '.'
                    if not os.path.exists(storage_dir):
                        try:
                            os.makedirs(storage_dir, exist_ok=True)
                        except Exception as e:
                            return ValidationResult(False, f"Cannot create vector database storage directory: {e}")
            
            return ValidationResult(True, f"Vector database configuration is valid ({vector_config.get('type', 'distributed')})")
            
        except Exception as e:
            return ValidationResult(False, f"Vector database configuration validation failed: {e}")
    
    def validate_file_paths(self) -> ValidationResult:
        """Validate required file paths and directories"""
        try:
            required_dirs = [
                'temp_documents',
                'storage',
                'cache',
                'parsed_outputs'
            ]
            
            missing_dirs = []
            for dir_name in required_dirs:
                dir_path = Path(dir_name)
                if not dir_path.exists():
                    try:
                        dir_path.mkdir(parents=True, exist_ok=True)
                        logger.info(f"Created directory: {dir_path}")
                    except Exception as e:
                        missing_dirs.append(f"{dir_name}: {e}")
            
            if missing_dirs:
                return ValidationResult(
                    False, 
                    f"Failed to create required directories: {', '.join(missing_dirs)}"
                )
            
            return ValidationResult(True, "All required directories are available")
            
        except Exception as e:
            return ValidationResult(False, f"File path validation failed: {e}")
    
    def validate_security_configuration(self) -> ValidationResult:
        """Validate security-related configuration"""
        try:
            # Check allowed hosts
            if hasattr(self.settings, 'allowed_hosts'):
                if not isinstance(self.settings.allowed_hosts, list):
                    return ValidationResult(False, "Allowed hosts must be a list")
                
                if not self.settings.allowed_hosts:
                    logger.warning("No allowed hosts configured - this may be a security risk")
            
            # Check for development vs production settings
            if self.config_manager.is_production():
                if hasattr(self.settings, 'debug') and self.settings.debug:
                    return ValidationResult(False, "Debug mode should not be enabled in production")
                
                if hasattr(self.settings, 'cors_origins') and '*' in self.settings.cors_origins:
                    return ValidationResult(False, "Wildcard CORS origins should not be used in production")
            
            return ValidationResult(True, "Security configuration is valid")
            
        except Exception as e:
            return ValidationResult(False, f"Security configuration validation failed: {e}")
    
    def validate_performance_configuration(self) -> ValidationResult:
        """Validate performance-related configuration"""
        try:
            # Check connection pool settings
            pool_size = getattr(self.settings, 'connection_pool_size', 4)
            if not isinstance(pool_size, int) or pool_size <= 0:
                return ValidationResult(False, f"Invalid connection pool size: {pool_size}")
            
            if pool_size > 100:
                logger.warning(f"Large connection pool size: {pool_size}")
            
            # Check timeout settings
            timeout_settings = [
                ('request_timeout', 300),
                ('db_timeout', 60),
                ('redis_timeout', 30)
            ]
            
            for setting_name, default_value in timeout_settings:
                timeout_value = getattr(self.settings, setting_name, default_value)
                if not isinstance(timeout_value, (int, float)) or timeout_value <= 0:
                    return ValidationResult(False, f"Invalid {setting_name}: {timeout_value}")
            
            return ValidationResult(True, "Performance configuration is valid")
            
        except Exception as e:
            return ValidationResult(False, f"Performance configuration validation failed: {e}")
    
    def _is_port_available(self, host: str, port: int) -> bool:
        """Check if a port is available for binding"""
        import os
        
        # Skip port validation during development reloads
        # This prevents conflicts when uvicorn auto-reload restarts the server
        if self._is_reload_scenario():
            return True
            
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                result = sock.bind((host, port))
                return True
        except OSError:
            return False
    
    def _check_dns_resolution(self, hostname: str) -> bool:
        """Check if hostname can be resolved via DNS"""
        try:
            dns.resolver.resolve(hostname)
            return True
        except Exception:
            return False
    
    def _validate_ssl_certificate(self, hostname: str, port: int = 443) -> bool:
        """Validate SSL certificate for a hostname"""
        try:
            context = ssl.create_default_context()
            with socket.create_connection((hostname, port), timeout=5) as sock:
                with context.wrap_socket(sock, server_hostname=hostname) as ssock:
                    ssock.getpeercert()
                    return True
        except Exception:
            return False
    
    def _is_reload_scenario(self) -> bool:
        """Detect if we're in a reload scenario (uvicorn auto-reload)"""
        import os
        
        # Check for uvicorn reload indicators
        reload_indicators = [
            'RUN_MAIN',  # Set by uvicorn during reload
            'WERKZEUG_RUN_MAIN',  # Similar pattern from werkzeug
        ]
        
        for indicator in reload_indicators:
            if os.environ.get(indicator):
                return True
        
        # Check if we're in development mode and there are uvicorn-related processes
        if hasattr(self.config_manager, 'is_development') and self.config_manager.is_development():
            # In development mode, be more lenient with port validation
            # This helps avoid conflicts during auto-reload scenarios
            return True
            
        return False

class ServiceAvailabilityChecker:
    """Checks availability of external services before initialization"""
    
    def __init__(self, config_manager):
        self.config_manager = config_manager
        self.settings = config_manager.settings
    
    async def check_all_services(self) -> Dict[str, ValidationResult]:
        """Check availability of all external services"""
        results = {}
        
        # Check services concurrently
        tasks = {
            'database': self.check_database_availability(),
            'redis': self.check_redis_availability(),
        }
        
        # Wait for all checks to complete
        completed_tasks = await asyncio.gather(*tasks.values(), return_exceptions=True)
        
        for service_name, result in zip(tasks.keys(), completed_tasks):
            if isinstance(result, Exception):
                results[service_name] = ValidationResult(
                    False, 
                    f"Service check failed with exception: {result}"
                )
            else:
                results[service_name] = result
        
        return results
    
    async def check_database_availability(self) -> ValidationResult:
        """Check if database is available and accessible"""
        try:
            if not hasattr(self.settings, 'database_url') or not self.settings.database_url:
                return ValidationResult(False, "Database URL not configured")
            
            # Parse database URL to determine type
            parsed = urlparse(self.settings.database_url)
            
            if parsed.scheme in ['postgresql', 'postgres']:
                # PostgreSQL check
                try:
                    conn = await asyncpg.connect(
                        self.settings.database_url,
                        timeout=10.0
                    )
                    await conn.execute('SELECT 1')
                    await conn.close()
                    return ValidationResult(True, "PostgreSQL database is accessible")
                except asyncpg.InvalidCatalogNameError:
                    return ValidationResult(False, "Database does not exist")
                except asyncpg.InvalidPasswordError:
                    return ValidationResult(False, "Database authentication failed")
                except asyncpg.ConnectionDoesNotExistError:
                    return ValidationResult(False, "Cannot connect to database server")
                except asyncio.TimeoutError:
                    return ValidationResult(False, "Database connection timeout")
                except Exception as e:
                    return ValidationResult(False, f"PostgreSQL connection failed: {e}")
            
            elif parsed.scheme == 'sqlite':
                # SQLite check - verify file can be created/accessed
                db_path = parsed.path
                if db_path.startswith('///'):
                    db_path = db_path[3:]  # Remove leading ///
                
                # Ensure directory exists
                db_dir = os.path.dirname(db_path) if os.path.dirname(db_path) else '.'
                if not os.path.exists(db_dir):
                    try:
                        os.makedirs(db_dir, exist_ok=True)
                    except Exception as e:
                        return ValidationResult(False, f"Cannot create SQLite database directory: {e}")
                
                try:
                    # Try to create/access the database file
                    import sqlite3
                    conn = sqlite3.connect(db_path)
                    conn.execute('SELECT 1')
                    conn.close()
                    return ValidationResult(True, "SQLite database is accessible")
                except Exception as e:
                    return ValidationResult(False, f"SQLite connection failed: {e}")
            
            else:
                return ValidationResult(False, f"Unsupported database scheme: {parsed.scheme}")
                
        except Exception as e:
            return ValidationResult(False, f"Database availability check failed: {e}")
    
    async def check_redis_availability(self) -> ValidationResult:
        """Check if Redis is available"""
        # Check if Redis is required for distributed vector database
        vector_db_config = getattr(self.settings, 'vector_database', {})
        distributed_config = vector_db_config.get('distributed', {})
        is_redis_primary_backend = distributed_config.get('primary_backend') == 'redis'
        
        if not hasattr(self.settings, 'redis_url') or not self.settings.redis_url:
            if is_redis_primary_backend:
                return ValidationResult(False, "Redis not configured but required (primary vector database backend)")
            return ValidationResult(True, "Redis not configured (optional service)")
        
        try:
            # Try to connect to Redis
            redis = Redis.from_url(
                self.settings.redis_url,
                socket_timeout=10.0,
                socket_connect_timeout=10.0
            )
            
            # Test basic functionality
            await redis.ping()
            await redis.close()
            
            message = "Redis is available and responsive"
            if is_redis_primary_backend:
                message += " (primary vector database backend)"
            
            return ValidationResult(True, message)
            
        except asyncio.TimeoutError:
            message = "Redis connection timeout"
            if is_redis_primary_backend:
                message += " (CRITICAL: primary vector database backend)"
            return ValidationResult(False, message)
        except Exception as e:
            message = f"Redis availability check failed: {e}"
            if is_redis_primary_backend:
                message += " (CRITICAL: primary vector database backend)"
            return ValidationResult(False, message)
    
    async def check_network_connectivity(self) -> ValidationResult:
        """Check basic network connectivity"""
        try:
            # Test connectivity to a reliable external service
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=10)) as session:
                async with session.get('https://httpbin.org/status/200') as response:
                    if response.status == 200:
                        return ValidationResult(True, "Network connectivity is available")
                    else:
                        return ValidationResult(False, f"Network test failed with status {response.status}")
        
        except asyncio.TimeoutError:
            return ValidationResult(False, "Network connectivity test timeout")
        except Exception as e:
            return ValidationResult(False, f"Network connectivity check failed: {e}")

class StartupValidator:
    """Main startup validation orchestrator"""
    
    def __init__(self, config_manager):
        self.config_manager = config_manager
        self.config_validator = ConfigurationValidator(config_manager)
        self.service_checker = ServiceAvailabilityChecker(config_manager)
    
    async def validate_startup_requirements(self) -> Dict[str, Any]:
        """Validate all startup requirements"""
        logger.info("Starting startup validation...")
        
        # Phase 1: Configuration validation
        logger.info("Validating configuration...")
        config_results = self.config_validator.validate_all_configuration()
        
        # Phase 2: Service availability checks
        logger.info("Checking service availability...")
        service_results = await self.service_checker.check_all_services()
        
        # Compile results
        all_results = {
            'configuration': config_results,
            'services': service_results
        }
        
        # Determine overall status
        critical_failures = []
        warnings = []
        
        # Check for critical configuration failures
        for check_name, result in config_results.items():
            if not result.is_valid:
                if check_name in ['api_config', 'file_paths']:
                    critical_failures.append(f"Configuration: {check_name} - {result.message}")
                else:
                    warnings.append(f"Configuration: {check_name} - {result.message}")
        
        # Check for service failures
        for service_name, result in service_results.items():
            if not result.is_valid:
                if service_name == 'database':
                    warnings.append(f"Service: {service_name} - {result.message}")
                else:
                    warnings.append(f"Service: {service_name} - {result.message}")
        
        # Compile summary
        summary = {
            'overall_status': 'CRITICAL_FAILURE' if critical_failures else ('WARNING' if warnings else 'SUCCESS'),
            'critical_failures': critical_failures,
            'warnings': warnings,
            'details': all_results
        }
        
        # Log results
        if critical_failures:
            logger.error(f"Startup validation failed with critical errors: {critical_failures}")
        elif warnings:
            logger.warning(f"Startup validation completed with warnings: {warnings}")
        else:
            logger.info("Startup validation completed successfully")
        
        return summary
    
    def can_start_application(self, validation_results: Dict[str, Any]) -> Tuple[bool, str]:
        """Determine if the application can start based on validation results"""
        if validation_results['overall_status'] == 'CRITICAL_FAILURE':
            return False, f"Critical failures prevent startup: {'; '.join(validation_results['critical_failures'])}"
        
        if validation_results['overall_status'] == 'WARNING':
            return True, f"Application can start with warnings: {'; '.join(validation_results['warnings'])}"
        
        return True, "All validation checks passed"