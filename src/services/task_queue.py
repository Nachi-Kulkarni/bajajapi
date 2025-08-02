"""Async Task Queue System for Batch Processing and Long Operations"""

import asyncio
import logging
import json
import time
import uuid
from typing import Dict, Any, Optional, List, Callable, Awaitable, Union
from dataclasses import dataclass, asdict
from enum import Enum
from datetime import datetime, timedelta
import pickle
from pathlib import Path

# Redis for distributed task queue
try:
    import redis.asyncio as aioredis
    REDIS_AVAILABLE = True
except ImportError:
    REDIS_AVAILABLE = False
    logging.warning("Redis not available for distributed task queue")

logger = logging.getLogger(__name__)

class TaskStatus(Enum):
    """Task execution status"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    RETRY = "retry"

class TaskPriority(Enum):
    """Task priority levels"""
    LOW = 1
    NORMAL = 2
    HIGH = 3
    CRITICAL = 4

@dataclass
class TaskResult:
    """Task execution result"""
    task_id: str
    status: TaskStatus
    result: Any = None
    error: Optional[str] = None
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    execution_time: Optional[float] = None
    retry_count: int = 0
    metadata: Dict[str, Any] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        data = asdict(self)
        data['status'] = self.status.value
        if self.start_time:
            data['start_time'] = self.start_time.isoformat()
        if self.end_time:
            data['end_time'] = self.end_time.isoformat()
        return data

@dataclass
class Task:
    """Task definition"""
    task_id: str
    task_type: str
    payload: Dict[str, Any]
    priority: TaskPriority = TaskPriority.NORMAL
    max_retries: int = 3
    retry_delay: float = 1.0
    timeout: Optional[float] = None
    created_at: datetime = None
    scheduled_at: Optional[datetime] = None
    metadata: Dict[str, Any] = None

    def __post_init__(self):
        if self.created_at is None:
            self.created_at = datetime.now()
        if self.metadata is None:
            self.metadata = {}

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        data = asdict(self)
        data['priority'] = self.priority.value
        data['created_at'] = self.created_at.isoformat()
        if self.scheduled_at:
            data['scheduled_at'] = self.scheduled_at.isoformat()
        return data

class TaskHandler:
    """Base class for task handlers"""
    
    async def execute(self, task: Task) -> Any:
        """Execute the task and return result"""
        raise NotImplementedError
    
    async def on_success(self, task: Task, result: Any):
        """Called when task completes successfully"""
        pass
    
    async def on_failure(self, task: Task, error: Exception):
        """Called when task fails"""
        pass
    
    async def on_retry(self, task: Task, error: Exception, retry_count: int):
        """Called when task is retried"""
        pass

class InMemoryTaskQueue:
    """In-memory task queue implementation"""
    
    def __init__(self):
        self.pending_tasks = asyncio.PriorityQueue()
        self.running_tasks: Dict[str, Task] = {}
        self.completed_tasks: Dict[str, TaskResult] = {}
        self.task_results: Dict[str, TaskResult] = {}
        self._task_counter = 0
    
    async def enqueue(self, task: Task) -> str:
        """Add task to queue"""
        # Use negative priority for correct ordering (higher priority first)
        priority = -task.priority.value
        await self.pending_tasks.put((priority, self._task_counter, task))
        self._task_counter += 1
        
        # Initialize task result
        self.task_results[task.task_id] = TaskResult(
            task_id=task.task_id,
            status=TaskStatus.PENDING,
            metadata=task.metadata.copy()
        )
        
        logger.info(f"Task {task.task_id} enqueued with priority {task.priority.name}")
        return task.task_id
    
    async def dequeue(self) -> Optional[Task]:
        """Get next task from queue"""
        try:
            _, _, task = await asyncio.wait_for(self.pending_tasks.get(), timeout=1.0)
            self.running_tasks[task.task_id] = task
            
            # Update task result status
            if task.task_id in self.task_results:
                self.task_results[task.task_id].status = TaskStatus.RUNNING
                self.task_results[task.task_id].start_time = datetime.now()
            
            return task
        except asyncio.TimeoutError:
            return None
    
    async def complete_task(self, task_id: str, result: Any = None, error: Optional[str] = None):
        """Mark task as completed"""
        if task_id in self.running_tasks:
            del self.running_tasks[task_id]
        
        if task_id in self.task_results:
            task_result = self.task_results[task_id]
            task_result.end_time = datetime.now()
            task_result.result = result
            task_result.error = error
            task_result.status = TaskStatus.COMPLETED if error is None else TaskStatus.FAILED
            
            if task_result.start_time:
                task_result.execution_time = (task_result.end_time - task_result.start_time).total_seconds()
            
            self.completed_tasks[task_id] = task_result
    
    async def get_task_result(self, task_id: str) -> Optional[TaskResult]:
        """Get task result by ID"""
        return self.task_results.get(task_id)
    
    async def get_queue_stats(self) -> Dict[str, Any]:
        """Get queue statistics"""
        return {
            'pending_tasks': self.pending_tasks.qsize(),
            'running_tasks': len(self.running_tasks),
            'completed_tasks': len(self.completed_tasks),
            'total_tasks': len(self.task_results)
        }

class RedisTaskQueue:
    """Redis-based distributed task queue"""
    
    def __init__(self, redis_url: str, queue_name: str = "task_queue"):
        self.redis_url = redis_url
        self.queue_name = queue_name
        self.redis_client = None
        self.running_tasks: Dict[str, Task] = {}
    
    async def initialize(self):
        """Initialize Redis connection"""
        if not REDIS_AVAILABLE:
            raise ImportError("Redis not available. Install with: pip install redis")
        
        self.redis_client = aioredis.from_url(self.redis_url)
        await self.redis_client.ping()
        logger.info(f"Redis task queue initialized: {self.queue_name}")
    
    async def enqueue(self, task: Task) -> str:
        """Add task to Redis queue"""
        if not self.redis_client:
            await self.initialize()
        
        # Serialize task
        task_data = json.dumps(task.to_dict())
        
        # Add to priority queue (using sorted set)
        score = -task.priority.value  # Higher priority = lower score
        await self.redis_client.zadd(f"{self.queue_name}:pending", {task_data: score})
        
        # Store task result
        result = TaskResult(
            task_id=task.task_id,
            status=TaskStatus.PENDING,
            metadata=task.metadata.copy()
        )
        await self.redis_client.hset(
            f"{self.queue_name}:results",
            task.task_id,
            json.dumps(result.to_dict())
        )
        
        logger.info(f"Task {task.task_id} enqueued to Redis with priority {task.priority.name}")
        return task.task_id
    
    async def dequeue(self) -> Optional[Task]:
        """Get next task from Redis queue"""
        if not self.redis_client:
            return None
        
        # Get highest priority task
        result = await self.redis_client.zpopmin(f"{self.queue_name}:pending")
        
        if result:
            task_data, _ = result[0]
            task_dict = json.loads(task_data)
            
            # Reconstruct task
            task = Task(
                task_id=task_dict['task_id'],
                task_type=task_dict['task_type'],
                payload=task_dict['payload'],
                priority=TaskPriority(task_dict['priority']),
                max_retries=task_dict['max_retries'],
                retry_delay=task_dict['retry_delay'],
                timeout=task_dict.get('timeout'),
                created_at=datetime.fromisoformat(task_dict['created_at']),
                scheduled_at=datetime.fromisoformat(task_dict['scheduled_at']) if task_dict.get('scheduled_at') else None,
                metadata=task_dict.get('metadata', {})
            )
            
            self.running_tasks[task.task_id] = task
            
            # Update task status
            await self._update_task_status(task.task_id, TaskStatus.RUNNING, start_time=datetime.now())
            
            return task
        
        return None
    
    async def complete_task(self, task_id: str, result: Any = None, error: Optional[str] = None):
        """Mark task as completed in Redis"""
        if task_id in self.running_tasks:
            del self.running_tasks[task_id]
        
        status = TaskStatus.COMPLETED if error is None else TaskStatus.FAILED
        await self._update_task_status(
            task_id, status, 
            end_time=datetime.now(),
            result=result,
            error=error
        )
    
    async def _update_task_status(self, task_id: str, status: TaskStatus, **kwargs):
        """Update task status in Redis"""
        # Get current result
        current_data = await self.redis_client.hget(f"{self.queue_name}:results", task_id)
        if current_data:
            result_dict = json.loads(current_data)
            result = TaskResult(**result_dict)
        else:
            result = TaskResult(task_id=task_id, status=status)
        
        # Update fields
        result.status = status
        for key, value in kwargs.items():
            if hasattr(result, key):
                setattr(result, key, value)
        
        # Calculate execution time if both start and end times are available
        if result.start_time and result.end_time:
            if isinstance(result.start_time, str):
                result.start_time = datetime.fromisoformat(result.start_time)
            if isinstance(result.end_time, str):
                result.end_time = datetime.fromisoformat(result.end_time)
            result.execution_time = (result.end_time - result.start_time).total_seconds()
        
        # Store updated result
        await self.redis_client.hset(
            f"{self.queue_name}:results",
            task_id,
            json.dumps(result.to_dict())
        )
    
    async def get_task_result(self, task_id: str) -> Optional[TaskResult]:
        """Get task result from Redis"""
        if not self.redis_client:
            return None
        
        result_data = await self.redis_client.hget(f"{self.queue_name}:results", task_id)
        if result_data:
            result_dict = json.loads(result_data)
            return TaskResult(**result_dict)
        return None
    
    async def get_queue_stats(self) -> Dict[str, Any]:
        """Get Redis queue statistics"""
        if not self.redis_client:
            return {}
        
        pending_count = await self.redis_client.zcard(f"{self.queue_name}:pending")
        total_results = await self.redis_client.hlen(f"{self.queue_name}:results")
        
        return {
            'pending_tasks': pending_count,
            'running_tasks': len(self.running_tasks),
            'total_tasks': total_results,
            'queue_name': self.queue_name
        }
    
    async def close(self):
        """Close Redis connection"""
        if self.redis_client:
            await self.redis_client.close()

class TaskWorker:
    """Task worker that processes tasks from queue"""
    
    def __init__(self, queue: Union[InMemoryTaskQueue, RedisTaskQueue], 
                 handlers: Dict[str, TaskHandler], worker_id: str = None):
        self.queue = queue
        self.handlers = handlers
        self.worker_id = worker_id or f"worker-{uuid.uuid4().hex[:8]}"
        self.running = False
        self.processed_count = 0
        self.error_count = 0
    
    async def start(self):
        """Start processing tasks"""
        self.running = True
        logger.info(f"Task worker {self.worker_id} started")
        
        while self.running:
            try:
                task = await self.queue.dequeue()
                if task:
                    await self._process_task(task)
                else:
                    # No tasks available, wait a bit
                    await asyncio.sleep(0.1)
            except Exception as e:
                logger.error(f"Worker {self.worker_id} error: {e}")
                await asyncio.sleep(1.0)
    
    async def stop(self):
        """Stop processing tasks"""
        self.running = False
        logger.info(f"Task worker {self.worker_id} stopped")
    
    async def _process_task(self, task: Task):
        """Process a single task"""
        handler = self.handlers.get(task.task_type)
        if not handler:
            error_msg = f"No handler found for task type: {task.task_type}"
            logger.error(error_msg)
            await self.queue.complete_task(task.task_id, error=error_msg)
            self.error_count += 1
            return
        
        retry_count = 0
        last_error = None
        
        while retry_count <= task.max_retries:
            try:
                logger.info(f"Processing task {task.task_id} (attempt {retry_count + 1})")
                
                # Execute task with timeout
                if task.timeout:
                    result = await asyncio.wait_for(
                        handler.execute(task),
                        timeout=task.timeout
                    )
                else:
                    result = await handler.execute(task)
                
                # Task completed successfully
                await handler.on_success(task, result)
                await self.queue.complete_task(task.task_id, result=result)
                self.processed_count += 1
                
                logger.info(f"Task {task.task_id} completed successfully")
                return
                
            except Exception as e:
                last_error = e
                retry_count += 1
                
                logger.warning(f"Task {task.task_id} failed (attempt {retry_count}): {e}")
                
                if retry_count <= task.max_retries:
                    await handler.on_retry(task, e, retry_count)
                    await asyncio.sleep(task.retry_delay * (2 ** (retry_count - 1)))
                else:
                    await handler.on_failure(task, e)
                    break
        
        # Task failed after all retries
        error_msg = f"Task failed after {task.max_retries + 1} attempts: {last_error}"
        await self.queue.complete_task(task.task_id, error=error_msg)
        self.error_count += 1
        logger.error(f"Task {task.task_id} failed permanently: {error_msg}")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get worker statistics"""
        return {
            'worker_id': self.worker_id,
            'running': self.running,
            'processed_count': self.processed_count,
            'error_count': self.error_count,
            'success_rate': self.processed_count / max(1, self.processed_count + self.error_count)
        }

class TaskQueueManager:
    """Main task queue manager"""
    
    def __init__(self, use_redis: bool = False, redis_url: str = None, 
                 queue_name: str = "task_queue", num_workers: int = 4):
        self.use_redis = use_redis
        self.redis_url = redis_url
        self.queue_name = queue_name
        self.num_workers = num_workers
        
        # Initialize queue
        if use_redis and redis_url:
            self.queue = RedisTaskQueue(redis_url, queue_name)
        else:
            self.queue = InMemoryTaskQueue()
        
        self.handlers: Dict[str, TaskHandler] = {}
        self.workers: List[TaskWorker] = []
        self.worker_tasks: List[asyncio.Task] = []
    
    def register_handler(self, task_type: str, handler: TaskHandler):
        """Register a task handler"""
        self.handlers[task_type] = handler
        logger.info(f"Registered handler for task type: {task_type}")
    
    async def start(self):
        """Start the task queue manager"""
        # Initialize queue if needed
        if hasattr(self.queue, 'initialize'):
            await self.queue.initialize()
        
        # Start workers
        for i in range(self.num_workers):
            worker = TaskWorker(self.queue, self.handlers, f"worker-{i}")
            self.workers.append(worker)
            
            worker_task = asyncio.create_task(worker.start())
            self.worker_tasks.append(worker_task)
        
        logger.info(f"Task queue manager started with {self.num_workers} workers")
    
    async def stop(self):
        """Stop the task queue manager"""
        # Stop workers
        for worker in self.workers:
            await worker.stop()
        
        # Cancel worker tasks
        for task in self.worker_tasks:
            task.cancel()
        
        # Wait for tasks to complete
        if self.worker_tasks:
            await asyncio.gather(*self.worker_tasks, return_exceptions=True)
        
        # Close queue if needed
        if hasattr(self.queue, 'close'):
            await self.queue.close()
        
        logger.info("Task queue manager stopped")
    
    async def submit_task(self, task_type: str, payload: Dict[str, Any], 
                         priority: TaskPriority = TaskPriority.NORMAL,
                         max_retries: int = 3, timeout: Optional[float] = None,
                         metadata: Optional[Dict[str, Any]] = None) -> str:
        """Submit a task to the queue"""
        task = Task(
            task_id=f"{task_type}-{uuid.uuid4().hex[:8]}",
            task_type=task_type,
            payload=payload,
            priority=priority,
            max_retries=max_retries,
            timeout=timeout,
            metadata=metadata or {}
        )
        
        return await self.queue.enqueue(task)
    
    async def get_task_result(self, task_id: str) -> Optional[TaskResult]:
        """Get task result"""
        return await self.queue.get_task_result(task_id)
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get comprehensive statistics"""
        queue_stats = await self.queue.get_queue_stats()
        worker_stats = [worker.get_stats() for worker in self.workers]
        
        return {
            'queue': queue_stats,
            'workers': worker_stats,
            'handlers': list(self.handlers.keys()),
            'use_redis': self.use_redis
        }

# Global task queue manager instance
_task_queue_manager = None

def get_task_queue_manager() -> Optional[TaskQueueManager]:
    """Get global task queue manager instance"""
    return _task_queue_manager

async def initialize_task_queue(use_redis: bool = False, redis_url: str = None,
                               queue_name: str = "task_queue", 
                               num_workers: int = 4) -> TaskQueueManager:
    """Initialize global task queue manager"""
    global _task_queue_manager
    
    if _task_queue_manager:
        await _task_queue_manager.stop()
    
    _task_queue_manager = TaskQueueManager(
        use_redis=use_redis,
        redis_url=redis_url,
        queue_name=queue_name,
        num_workers=num_workers
    )
    
    await _task_queue_manager.start()
    return _task_queue_manager

async def close_task_queue():
    """Close global task queue manager"""
    global _task_queue_manager
    
    if _task_queue_manager:
        await _task_queue_manager.stop()
        _task_queue_manager = None