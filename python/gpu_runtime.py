#!/usr/bin/env python3
"""
gpu_runtime.py - GPU Engine Entry Point

Main entry point for HyperNEAT GPU runtime.
Handles Erlang port communication and agent execution.
"""

import sys
import os
import logging
import time
from collections import deque
from pathlib import Path
from typing import Tuple, Optional, Any, Deque, Dict

# Force unbuffered I/O
os.environ['PYTHONUNBUFFERED'] = '1'

from executor import Executor
from batched_executor import BatchedAgentExecutor

def setup_logging():
    """Configure logging."""
    log_path = Path(__file__).parent.parent / 'data' / 'logs' / 'gpu_engine.log'
    log_path.parent.mkdir(parents=True, exist_ok=True)
    
    logging.basicConfig(
        filename=log_path,
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

def read_command() -> Tuple[Optional[str], Any]:
    """
    Read next command from Erlang port.
    Uses plain text line-based protocol (newline-terminated).
    Returns: (command_type, payload) or ('EOF', None) on EOF, ('INVALID', line) on parse error
    """
    logger = logging.getLogger('gpu_runtime')
    try:
        # Read line-by-line (plain text, newline-terminated)
        line = sys.stdin.readline()
        if not line:
            return 'EOF', None  # EOF - stdin closed
        
        line = line.strip()
        if not line:
            return 'INVALID', None  # Empty line - ignore
        
        parts = line.split()
        if not parts:
            return 'INVALID', line  # No tokens - invalid
        
        command = parts[0]
        
        if command == 'HANDSHAKE':
            return 'HANDSHAKE', None
        elif command == 'EVAL':
            if len(parts) < 3:
                logger.warning(f"Invalid EVAL format: {line}")
                return 'INVALID', line
            return 'EVAL', {
                'spec_id': parts[1],
                'agent_id': ' '.join(parts[2:])
            }
        elif command == 'SHUTDOWN':
            return 'SHUTDOWN', None
        else:
            logger.warning(f"Unknown command: {command} in line: {line}")
            return 'INVALID', line  # Unknown command - ignore but don't exit
            
    except Exception as e:
        logger.error(f"Read error: {e}", exc_info=True)
        return 'EOF', None  # Exception during read - treat as EOF

def write_response(response: str):
    """
    Write plain text response to Erlang port (newline-terminated).
    
    Matching working example approach:
    - Plain text responses, newline-terminated
    - No length prefixes (Erlang reads line-by-line)
    - Simple and efficient for small responses
    """
    logger = logging.getLogger('gpu_runtime')
    try:
        if not response.endswith('\n'):
            response += '\n'
        
        # Write plain text (no length prefix)
        data = response.encode('utf-8')
        bytes_written = sys.stdout.buffer.write(data)
        sys.stdout.buffer.flush()  # Critical: flush immediately
        
        logger.info(f"Wrote {bytes_written} bytes: {data.decode('utf-8', errors='replace')[:50].strip()}")
        
        if bytes_written != len(data):
            raise IOError(f"Partial write: wrote {bytes_written}/{len(data)} bytes")
            
    except Exception as e:
        logger.error(f"Write error: {e}", exc_info=True)
        raise

def enqueue_eval(executor: Executor, pending: Deque[Dict[str, Any]], payload: Dict[str, str], batch_size: int, batch_timeout_ms: int):
    """
    Queue an EVAL request for batching. Flushes when size/timeout is hit.
    """
    spec_id = payload.get('spec_id')
    agent_id_str = payload.get('agent_id', '')
    if not spec_id:
        write_response(f"ERROR {spec_id} {agent_id_str} missing_spec_id")
        return
    
    pending.append({
        'spec_id': spec_id,
        'agent_id': agent_id_str,
        'enqueued_at': time.perf_counter()
    })
    flush_pending_batches(executor, pending, batch_size, batch_timeout_ms, force=False)

def flush_pending_batches(executor: Executor, pending: Deque[Dict[str, Any]], batch_size: int, batch_timeout_ms: int, force: bool):
    """
    Execute pending evals in a batch (Python-side) and emit RESULT lines.
    """
    logger = logging.getLogger('gpu_runtime')
    if not pending:
        return
    
    now = time.perf_counter()
    oldest_age_ms = (now - pending[0]['enqueued_at']) * 1000.0
    if not force and len(pending) < batch_size and oldest_age_ms < batch_timeout_ms:
        return
    
    # Pop a batch up to batch_size or all if forcing/timeout
    batch_entries = []
    while pending and (force or len(batch_entries) < batch_size or ((now - pending[0]['enqueued_at']) * 1000.0) >= batch_timeout_ms):
        batch_entries.append(pending.popleft())
    
    if not batch_entries:
        return
    
    # Load specs
    specs = []
    valid_entries = []
    for entry in batch_entries:
        spec = executor.spec_cache.get_spec(entry['spec_id'])
        if spec is None:
            write_response(f"ERROR {entry['spec_id']} {entry['agent_id']} spec_not_found")
        else:
            specs.append(spec)
            valid_entries.append(entry)
    
    if not specs:
        return
    
    logger.info(f"BATCH_EXEC | size={len(specs)}")
    start_time = time.perf_counter()
    executor_batch = BatchedAgentExecutor(specs, device=executor.device)
    results = executor_batch.execute_episode()
    exec_time_ms = int((time.perf_counter() - start_time) * 1000)
    
    # Emit per-agent RESULT lines in the same order
    for entry, result in zip(valid_entries, results):
        fitness_scaled = int(result['fitness'] * 1000)
        write_response(
            f"RESULT {entry['spec_id']} {entry['agent_id']} {fitness_scaled} {result['cycles']} {exec_time_ms} {str(result.get('goal', False)).lower()}"
        )

def main():
    setup_logging()
    logger = logging.getLogger('gpu_runtime')
    logger.info("GPU Runtime Starting")
    
    # Batching configuration (Python-side)
    batch_size = int(os.getenv('GPU_BATCH_SIZE', '8'))
    batch_timeout_ms = int(os.getenv('GPU_BATCH_TIMEOUT_MS', '100'))
    pending: Deque[Dict[str, Any]] = deque()
    
    # Initialize executor before entering command loop
    # (This happens before we start reading commands)
    try:
        executor = Executor()
        logger.info(f"Initialized on device: {executor.device}")
    except Exception as e:
        logger.critical(f"Failed to initialize executor: {e}", exc_info=True)
        sys.exit(1)
    
    # Now ready to receive commands
    logger.info("Ready to receive commands")
    
    # Test print to verify stdout is working - use buffer.write to ensure it goes through
    sys.stdout.buffer.write(b"PYTHON_STARTED\n")
    sys.stdout.buffer.flush()
    logger.info("Sent PYTHON_STARTED signal to Erlang")
    
    try:
        while True:
            cmd, payload = read_command()
            
            if cmd == 'EOF':
                # Flush any pending batch before exit
                flush_pending_batches(executor, pending, batch_size, batch_timeout_ms, force=True)
                logger.info("Stdin closed. Exiting.")
                break
            
            elif cmd == 'INVALID':
                logger.warning(f"Ignoring invalid command: {payload}")
                continue  # Don't exit on invalid commands
            
            elif cmd == 'HANDSHAKE':
                logger.info("Received HANDSHAKE, sending ACK")
                try:
                    write_response("ACK")
                    logger.info("ACK sent successfully, flushed to stdout")
                except Exception as e:
                    logger.error(f"Failed to send ACK: {e}", exc_info=True)
                    raise
            
            elif cmd == 'SHUTDOWN':
                logger.info("Received SHUTDOWN. Exiting.")
                break
            
            elif cmd == 'EVAL':
                try:
                    enqueue_eval(executor, pending, payload, batch_size, batch_timeout_ms)
                except Exception as e:
                    logger.error(f"EVAL enqueue error: {e}", exc_info=True)
                    spec_id = payload.get('spec_id', 'unknown')
                    agent_id = payload.get('agent_id', 'unknown')
                    write_response(f"ERROR {spec_id} {agent_id} {str(e).replace(' ', '_')}")
            
            else:
                logger.warning(f"Unexpected command: {cmd}")
                
    except Exception as e:
        logger.critical(f"Fatal error: {e}", exc_info=True)
        sys.exit(1)

if __name__ == "__main__":
    main()
