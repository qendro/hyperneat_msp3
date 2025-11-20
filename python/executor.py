#!/usr/bin/env python3
"""
executor.py - GPU Execution Manager

Purpose: Manage GPU resources and agent execution.
Responsibilities:
- Select and initialize compute device (MPS/CUDA/CPU)
- Execute batches of agents using BatchedAgentExecutor
"""

import torch
import logging
import time
from typing import List, Dict, Any, Optional

from batched_executor import BatchedAgentExecutor
from spec_loader import build_agent_spec, AgentSpec
from spec_cache import SpecCache
import config

class Executor:
    """
    Manages GPU execution of agent batches.
    """
    
    def __init__(self, device: Optional[str] = None):
        self.logger = logging.getLogger('gpu_runtime')
        self.device = self._select_device(device)
        self.spec_cache = SpecCache.get_instance()
        
    def _select_device(self, requested: Optional[str]) -> str:
        """Select best available device."""
        if requested:
            return requested
        
        # Check MPS (macOS only) - safely check if backend exists
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            self.logger.info("Auto-selected device: mps")
            return 'mps'
        elif torch.cuda.is_available():
            self.logger.info("Auto-selected device: cuda")
            return 'cuda'
        else:
            self.logger.info("Auto-selected device: cpu")
            return 'cpu'

    def submit_batch(self, payload: Any) -> str:
        """
        Process a BATCH_EVAL payload.
        
        Args:
            payload: Decoded ETF payload containing specs and request ID
            
        Returns:
            Response string for Erlang
        """
        try:
            # Extract request ID and specs
            request_id = payload.get('request_id')
            raw_specs = payload.get('batch_evaluate', [])
            
            self.logger.info(f"Processing batch: request_id={request_id}, num_specs={len(raw_specs)}")
            
            if not raw_specs:
                return f"ERROR empty_batch {request_id}"
                
            # Build specs
            specs: List[AgentSpec] = []
            for i, raw in enumerate(raw_specs):
                try:
                    spec = build_agent_spec(raw)
                    specs.append(spec)
                except Exception as e:
                    self.logger.error(f"Failed to build spec {i}: {e}", exc_info=True)
                    raise
            
            if not specs:
                return f"ERROR no_valid_specs {request_id}"
            
            self.logger.info(
                f"Built {len(specs)} specs, batch_size={len(specs)}, "
                f"cycles={specs[0].tuning.max_attempts}, "
                f"price_data_length={len(specs[0].scape_data.prices)}"
            )
            
            # Execute
            start_time = time.perf_counter()
            
            # Create batched executor (new architecture)
            self.logger.info("Creating BatchedAgentExecutor...")
            executor = BatchedAgentExecutor(specs, device=self.device)
            self.logger.info("BatchedAgentExecutor created, executing episode...")
            
            # Run episode
            results = executor.execute_episode()
            self.logger.info(f"Episode completed, got {len(results)} results")
            
            exec_time = (time.perf_counter() - start_time) * 1000
            self.logger.info(f"Batch execution time: {exec_time:.1f}ms")
            
            # Format response
            response = self._format_response(request_id, results, exec_time)
            self.logger.info(f"Response formatted, length={len(response)}")
            return response
            
        except Exception as e:
            self.logger.error(f"Batch execution failed: {e}", exc_info=True)
            return f"ERROR {str(e).replace(' ', '_')}"
            
    def _format_response(self, request_id: Any, results: List[Dict], exec_time: float) -> str:
        """
        Format results into Erlang-compatible string.
        Format: "BATCH <req_id> <id1> <fit1> <cyc1> <time1> <goal1> ..."
        """
        parts = ["BATCH", str(request_id)]
        
        for res in results:
            agent_id = res['agent_id']
            # Format tuple ID if needed
            if isinstance(agent_id, tuple):
                id_str = "{" + ",".join(str(x) for x in agent_id) + "}"
            else:
                id_str = str(agent_id)
            
            # Clean ID string
            id_str = id_str.replace(' ', '_')
            
            # Scale fitness for integer transport (standard practice in this system)
            fitness_scaled = int(res['fitness'] * 1000)
            
            parts.extend([
                id_str,
                str(fitness_scaled),
                str(res['cycles']),
                str(int(exec_time)), # Use batch time for all, or individual if tracked
                str(res.get('goal', False)).lower()
            ])
            
        return " ".join(parts)
    
    def submit_eval(self, payload: Dict[str, str]) -> str:
        """
        Process a single EVAL request.
        Erlang sends: {'spec_id': 'agent_...', 'agent_id': '{...}'}
        
        Args:
            payload: Dict with 'spec_id' and 'agent_id'
            
        Returns:
            Response string: "RESULT <spec_id> <agent_id> <fitness> <cycles> <time> <goal>"
        """
        try:
            spec_id = payload.get('spec_id')
            agent_id_str = payload.get('agent_id', '')
            
            if not spec_id:
                return f"ERROR {spec_id} {agent_id_str} missing_spec_id"
            
            self.logger.info(f"Processing EVAL: spec_id={spec_id}, agent_id={agent_id_str}")
            
            # Load spec from cache/filesystem
            spec = self.spec_cache.get_spec(spec_id)
            if spec is None:
                self.logger.error(f"Spec not found: {spec_id}")
                return f"ERROR {spec_id} {agent_id_str} spec_not_found"
            
            # Execute single agent
            start_time = time.perf_counter()
            
            self.logger.info(
                f"Executing agent: cycles={spec.tuning.max_attempts}, "
                f"price_data_length={len(spec.scape_data.prices)}"
            )
            
            # Create batched executor (works with single agent too)
            executor = BatchedAgentExecutor([spec], device=self.device)
            results = executor.execute_episode()
            
            exec_time = (time.perf_counter() - start_time) * 1000
            self.logger.info(f"Execution completed in {exec_time:.1f}ms")
            
            if not results:
                return f"ERROR {spec_id} {agent_id_str} no_results"
            
            # Format response: "RESULT <spec_id> <agent_id> <fitness> <cycles> <time> <goal>"
            # Note: Erlang splits by space, so agent_id (which may contain spaces) must be handled carefully
            # Erlang expects exactly 7 tokens: RESULT, spec_id, agent_id, fitness, cycles, time, goal
            result = results[0]
            fitness_scaled = int(result['fitness'] * 1000)
            
            # Use agent_id from the original payload (what Erlang sent us)
            # This ensures exact format matching - Erlang sent it as a string, we return it as-is
            # The agent_id_str from payload is already in Erlang's ~p format
            agent_id_formatted = agent_id_str  # Use exactly what Erlang sent
            
            response = f"RESULT {spec_id} {agent_id_formatted} {fitness_scaled} {result['cycles']} {int(exec_time)} {str(result.get('goal', False)).lower()}"
            self.logger.info(f"Sending response: {response}")
            self.logger.info(f"Response length: {len(response)} bytes, spec_id: {spec_id}")
            return response
            
        except Exception as e:
            self.logger.error(f"Eval execution failed: {e}", exc_info=True)
            spec_id = payload.get('spec_id', 'unknown')
            agent_id_str = payload.get('agent_id', 'unknown')
            error_msg = str(e).replace(' ', '_')
            return f"ERROR {spec_id} {agent_id_str} {error_msg}"
