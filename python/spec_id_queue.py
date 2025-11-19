#!/usr/bin/env python3
"""
spec_id_queue.py - Spec ID Queue Management

Purpose: Queue incoming spec IDs for batching with template-based grouping.
MANDATORY: Groups by template (substrate structure) because GPU requires same substrate dimensions.
"""

from typing import List, Dict, Tuple, Optional
from collections import defaultdict, deque
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass
class QueuedSpec:
    """Queued spec ID entry"""
    spec_id: str
    agent_id: str
    timestamp: float


class SpecIdQueue:
    """
    Queues incoming spec IDs and groups by template (substrate structure).
    MANDATORY grouping: GPU batching requires identical substrate dimensions.
    """
    
    def __init__(self, batch_size: int = 32, timeout_ms: int = 100):
        """
        Args:
            batch_size: Max spec IDs per batch (increased default for better GPU utilization)
            timeout_ms: Max milliseconds to wait before flushing
        """
        self.batch_size = batch_size
        self.timeout_ms = timeout_ms
        
        # Template -> deque of QueuedSpec
        # Template is (densities, linkform) tuple
        self.template_queues: Dict[Tuple, deque] = defaultdict(deque)
        
        # Track flush timers per template
        self.flush_timers: Dict[Tuple, float] = {}
    
    def add(self, spec_id: str, agent_id: str, template: Optional[Tuple] = None) -> Tuple:
        """
        Add spec ID to queue. Returns template key.
        
        Args:
            spec_id: Spec ID string
            agent_id: Agent ID string
            template: Optional template tuple (densities, linkform). If None, loads from cache.
        
        Returns:
            Template tuple (densities, linkform) for this spec
        """
        # Load spec to determine template if not provided (mandatory - need substrate structure)
        if template is None:
            from spec_cache import SpecCache
            cache = SpecCache.get_instance()
            
            result = cache.get_spec(spec_id)
            if result is None:
                # Can't determine template without spec - use placeholder
                # This should rarely happen (spec should be cached)
                template = ("unknown", "unknown")
            else:
                spec = result
                template = (tuple(spec.substrate.densities), spec.substrate.linkform)
        
        # Add to template-specific queue
        queued = QueuedSpec(spec_id=spec_id, agent_id=agent_id, timestamp=time.time())
        self.template_queues[template].append(queued)
        
        # Start flush timer if first entry for this template
        if template not in self.flush_timers:
            self.flush_timers[template] = time.time()
        
        return template
    
    def flush_ready(self) -> Dict[Tuple, List[QueuedSpec]]:
        """
        Get all ready batches (size >= batch_size or timeout exceeded).
        
        Returns:
            Dict mapping template -> list of QueuedSpec objects ready for batch execution
        """
        ready = {}
        now = time.time()
        elapsed_ms = lambda start: (now - start) * 1000
        
        for template, queue in list(self.template_queues.items()):
            timer_start = self.flush_timers.get(template, now)
            
            # Check if ready to flush
            if len(queue) >= self.batch_size or elapsed_ms(timer_start) >= self.timeout_ms:
                # Extract QueuedSpec objects (contain spec_id and agent_id)
                ready[template] = list(queue)
                
                # Clear queue and timer
                self.template_queues[template] = deque()
                self.flush_timers.pop(template, None)
        
        return ready
    
    def get_spec_ids(self, queued_specs: List[QueuedSpec]) -> List[str]:
        """Helper to extract spec IDs from QueuedSpec list"""
        return [q.spec_id for q in queued_specs]
    
    def get_batch(self, template: Tuple) -> Optional[List[str]]:
        """
        Get batch for specific template if ready.
        
        Args:
            template: Template tuple (densities, linkform)
        
        Returns:
            List of spec IDs if ready, None otherwise
        """
        queue = self.template_queues.get(template)
        if queue is None or len(queue) == 0:
            return None
        
        timer_start = self.flush_timers.get(template)
        if timer_start is None:
            return None
        
        now = time.time()
        elapsed_ms = (now - timer_start) * 1000
        
        if len(queue) >= self.batch_size or elapsed_ms >= self.timeout_ms:
            spec_ids = [q.spec_id for q in queue]
            self.template_queues[template] = deque()
            self.flush_timers.pop(template, None)
            return spec_ids
        
        return None

