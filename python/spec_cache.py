#!/usr/bin/env python3
"""
spec_cache.py - Spec Cache with Filesystem Storage

Purpose: LRU cache for agent specs loaded from filesystem.
"""

from typing import Optional, Dict
from pathlib import Path
import time
from collections import OrderedDict
from functools import lru_cache
import logging

from spec_loader import AgentSpec, decode_etf


class SpecCache:
    """
    LRU cache for agent specs with filesystem fallback.
    """
    
    _instance: Optional['SpecCache'] = None
    
    def __init__(self, max_size: int = 1000, spec_dir: Optional[str] = None):
        """
        Args:
            max_size: Max number of specs in cache
            spec_dir: Directory containing spec files (default: ../data/gpu_specs/)
        """
        self.max_size = max_size
        if spec_dir is None:
            # Default: relative to script location
            script_dir = Path(__file__).parent.parent
            self.spec_dir = script_dir / "data" / "gpu_specs"
        else:
            self.spec_dir = Path(spec_dir)
        self.cache: OrderedDict[str, AgentSpec] = OrderedDict()
        self.hit_count = 0
        self.miss_count = 0
    
    @classmethod
    def get_instance(cls) -> 'SpecCache':
        """Get singleton instance"""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    def get_spec(self, spec_id: str) -> Optional[AgentSpec]:
        """
        Get spec by spec ID (cache hit or filesystem load).
        
        Args:
            spec_id: Spec ID string (filename without .erl extension if needed)
        
        Returns:
            AgentSpec if found, None otherwise
        """
        logger = logging.getLogger('gpu_runtime')
        # Normalize spec_id (remove .erl if present)
        if spec_id.endswith('.erl'):
            spec_id = spec_id[:-4]
        
        # Check cache
        if spec_id in self.cache:
            # Move to end (most recently used)
            spec = self.cache.pop(spec_id)
            self.cache[spec_id] = spec
            self.hit_count += 1
            logger.info(f"SPEC_CACHE_HIT | spec_id={spec_id} size={len(self.cache)} hits={self.hit_count} misses={self.miss_count}")
            return spec
        
        # Cache miss - load from filesystem
        self.miss_count += 1
        logger.info(f"SPEC_CACHE_MISS | spec_id={spec_id} size={len(self.cache)} hits={self.hit_count} misses={self.miss_count}")
        spec = self._load_from_filesystem(spec_id)
        
        if spec is not None:
            # Add to cache
            self._add_to_cache(spec_id, spec)
        
        return spec
    
    def _load_from_filesystem(self, spec_id: str) -> Optional[AgentSpec]:
        """
        Load spec from filesystem by spec ID.
        
        Args:
            spec_id: Spec ID string
        
        Returns:
            AgentSpec if found, None otherwise
        """
        logger = logging.getLogger('gpu_runtime')
        # Ensure spec_id ends with .erl
        if not spec_id.endswith('.erl'):
            spec_id = spec_id + '.erl'
        
        filepath = self.spec_dir / spec_id
        
        if not filepath.exists():
            return None
        
        try:
            start = time.perf_counter()
            # Read ETF binary file
            with open(filepath, 'rb') as f:
                etf_data = f.read()
            
            # Decode ETF
            from spec_loader import build_agent_spec, erlang_to_python
            decoded = decode_etf(etf_data)
            raw_spec = erlang_to_python(decoded)
            
            # Build AgentSpec
            spec = build_agent_spec(raw_spec)
            load_ms = (time.perf_counter() - start) * 1000.0
            logger.info(f"SPEC_LOAD | spec_id={spec_id} bytes={len(etf_data)} load_ms={load_ms:.1f}")
            return spec
        
        except Exception as e:
            logger.error(f"Failed to load spec {spec_id}: {e}", exc_info=True)
            return None
    
    def _add_to_cache(self, spec_id: str, spec: AgentSpec):
        """Add spec to cache with LRU eviction"""
        # Remove .erl extension if present
        if spec_id.endswith('.erl'):
            spec_id = spec_id[:-4]
        
        # Evict oldest if at capacity
        if len(self.cache) >= self.max_size:
            self.cache.popitem(last=False)  # Remove oldest
        
        # Add to cache
        self.cache[spec_id] = spec
    
    def get_stats(self) -> Dict[str, int]:
        """Get cache statistics"""
        total = self.hit_count + self.miss_count
        hit_rate = self.hit_count / total if total > 0 else 0.0
        return {
            'size': len(self.cache),
            'max_size': self.max_size,
            'hits': self.hit_count,
            'misses': self.miss_count,
            'hit_rate': hit_rate
        }
