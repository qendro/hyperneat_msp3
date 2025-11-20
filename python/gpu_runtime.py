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
import threading

# Force unbuffered I/O
os.environ['PYTHONUNBUFFERED'] = '1'

from executor import Executor
from batched_executor import BatchedAgentExecutor
import config

def setup_logging():
    """Configure logging."""
    # Write into the same gpu_timing log used by qlog for a single timeline view
    log_path = Path(__file__).parent.parent / 'data' / 'logs' / 'Benchmarker' / 'gpu_timing.log'
    log_path.parent.mkdir(parents=True, exist_ok=True)
    
    logging.basicConfig(
        filename=log_path,
        level=getattr(logging, config.GPU_LOG_LEVEL, logging.INFO),
        format='%(asctime)s.%(msecs)03d [%(levelname)s] %(message)s',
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

def enqueue_eval(
    executor: Executor,
    pending: Deque[Dict[str, Any]],
    payload: Dict[str, str],
    batch_size: int,
    batch_timeout_ms: int,
    lock: threading.Lock,
    timer_ref: Dict[str, Optional[threading.Timer]],
    flush_event: threading.Event
):
    """
    Queue an EVAL request for batching. Flushes when size/timeout is hit.
    """
    logger = logging.getLogger('gpu_runtime')
    recv_ts = time.perf_counter()
    spec_id = payload.get('spec_id')
    agent_id_str = payload.get('agent_id', '')
    if not spec_id:
        write_response(f"ERROR {spec_id} {agent_id_str} missing_spec_id")
        return
    
    flush_now = False
    with lock:
        pending.append({
            'spec_id': spec_id,
            'agent_id': agent_id_str,
            'enqueued_at': recv_ts,
            'recv_ts': recv_ts
        })
        logger.info(f"CMD_RECV | spec_id={spec_id} agent_id={agent_id_str} queue_len={len(pending)}")
        
        # If we hit batch size, mark for immediate flush after releasing lock
        if len(pending) >= batch_size:
            _cancel_timer(timer_ref)
            flush_now = True
        else:
            # Start timer if none is running
            if timer_ref.get('timer') is None:
                delay = batch_timeout_ms / 1000.0
                timer = threading.Timer(delay, _timer_flush, args=(flush_event, timer_ref))
                timer.daemon = True
                timer_ref['timer'] = timer
                timer.start()
    
    if flush_now:
        flush_event.set()

def _timer_flush(flush_event: threading.Event, timer_ref: Dict[str, Optional[threading.Timer]]):
    """Timer callback to signal pending batch."""
    _cancel_timer(timer_ref)
    flush_event.set()

def _cancel_timer(timer_ref: Dict[str, Optional[threading.Timer]]):
    """Cancel and clear existing timer."""
    timer = timer_ref.get('timer')
    if timer is not None:
        timer.cancel()
    timer_ref['timer'] = None

def flush_pending_batches(executor: Executor, pending: Deque[Dict[str, Any]], batch_size: int, batch_timeout_ms: int, force: bool, lock: threading.Lock, timer_ref: Dict[str, Optional[threading.Timer]], trigger: str = "unknown"):
    """
    Execute pending evals in a batch (Python-side) and emit RESULT lines.
    
    Returns:
        True if a batch was executed, False otherwise.
    """
    logger = logging.getLogger('gpu_runtime')
    with lock:
        if not pending:
            return False
        
        now = time.perf_counter()
        oldest_age_ms = (now - pending[0]['enqueued_at']) * 1000.0
        if not force and len(pending) < batch_size and oldest_age_ms < batch_timeout_ms:
            return
        
        # Pop a batch up to batch_size or all if forcing/timeout
        batch_entries = []
        while pending and (force or len(batch_entries) < batch_size or ((now - pending[0]['enqueued_at']) * 1000.0) >= batch_timeout_ms):
            batch_entries.append(pending.popleft())
        
        # Clear timer if queue drained
        if not pending:
            _cancel_timer(timer_ref)
    
    if not batch_entries:
        return False
    
    batch_queue_ms = max((time.perf_counter() - e.get('recv_ts', now)) * 1000.0 for e in batch_entries)
    logger.info(
        f"BATCH_START | size={len(batch_entries)} trigger={trigger} force={force} "
        f"queue_max_ms={batch_queue_ms:.1f} pending_after={len(pending)}"
    )
    
    # Load specs
    spec_load_start = time.perf_counter()
    specs = []
    valid_entries = []
    for entry in batch_entries:
        spec = executor.spec_cache.get_spec(entry['spec_id'])
        if spec is None:
            write_response(f"ERROR {entry['spec_id']} {entry['agent_id']} spec_not_found")
            logger.info(f"BATCH_ERROR | spec_not_found spec_id={entry['spec_id']} agent_id={entry['agent_id']}")
        else:
            specs.append(spec)
            valid_entries.append(entry)
    
    spec_load_ms = (time.perf_counter() - spec_load_start) * 1000.0
    logger.info(f"BATCH_SPEC_READY | specs={len(specs)} load_ms={spec_load_ms:.1f}")
    
    if not specs:
        return False
    
    build_start = time.perf_counter()
    executor_batch = BatchedAgentExecutor(specs, device=executor.device)
    build_ms = (time.perf_counter() - build_start) * 1000.0
    logger.info(f"BATCH_BUILD | size={len(specs)} build_ms={build_ms:.1f}")
    
    exec_start = time.perf_counter()
    results = executor_batch.execute_episode()
    exec_time_ms = int((time.perf_counter() - exec_start) * 1000.0)
    logger.info(f"BATCH_EXEC_DONE | size={len(specs)} exec_ms={exec_time_ms}")
    
    # Emit per-agent RESULT lines in the same order
    now_send = time.perf_counter()
    for entry, result in zip(valid_entries, results):
        fitness_scaled = int(result['fitness'] * 1000)
        latency_ms = int((now_send - entry.get('recv_ts', exec_start)) * 1000.0)
        write_response(
            f"RESULT {entry['spec_id']} {entry['agent_id']} {fitness_scaled} {result['cycles']} {exec_time_ms} {str(result.get('goal', False)).lower()}"
        )
        logger.info(
            f"RESP_SENT | spec_id={entry['spec_id']} agent_id={entry['agent_id']} "
            f"latency_ms={latency_ms} exec_ms={exec_time_ms}"
        )
    return True

def worker_loop(executor: Executor, pending: Deque[Dict[str, Any]], batch_size: int, batch_timeout_ms: int, lock: threading.Lock, timer_ref: Dict[str, Optional[threading.Timer]], flush_event: threading.Event, stop_event: threading.Event):
    """Dedicated worker that handles batching/execution when signaled."""
    logger = logging.getLogger('gpu_runtime')
    logger.info("Worker loop started")
    while True:
        flush_event.wait()
        flush_event.clear()
        
        # Drain all available batches before sleeping again
        while True:
            if stop_event.is_set():
                # Force drain remaining
                drained = flush_pending_batches(executor, pending, batch_size, batch_timeout_ms, force=True, lock=lock, timer_ref=timer_ref, trigger="shutdown")
                if not drained:
                    logger.info("Worker stopping after drain")
                    return
            else:
                ran = flush_pending_batches(executor, pending, batch_size, batch_timeout_ms, force=False, lock=lock, timer_ref=timer_ref, trigger="signal")
                if not ran:
                    break

def main():
    setup_logging()
    logger = logging.getLogger('gpu_runtime')
    logger.info("GPU Runtime Starting")
    
    # Batching configuration (Python-side)
    batch_size = config.GPU_BATCH_SIZE
    batch_timeout_ms = config.GPU_BATCH_TIMEOUT_MS
    pending: Deque[Dict[str, Any]] = deque()
    pending_lock = threading.Lock()
    timer_ref: Dict[str, Optional[threading.Timer]] = {'timer': None}
    flush_event = threading.Event()
    stop_event = threading.Event()
    
    # Initialize executor before entering command loop
    # (This happens before we start reading commands)
    try:
        requested_device = None if config.GPU_DEVICE == 'auto' else config.GPU_DEVICE
        executor = Executor(device=requested_device)
        logger.info(f"Initialized on device: {executor.device}")
    except Exception as e:
        logger.critical(f"Failed to initialize executor: {e}", exc_info=True)
        sys.exit(1)
    
    # Now ready to receive commands
    logger.info("Ready to receive commands")
    
    # Start worker thread
    worker = threading.Thread(
        target=worker_loop,
        args=(executor, pending, batch_size, batch_timeout_ms, pending_lock, timer_ref, flush_event, stop_event),
        daemon=True
    )
    worker.start()
    
    # Test print to verify stdout is working - use buffer.write to ensure it goes through
    sys.stdout.buffer.write(b"PYTHON_STARTED\n")
    sys.stdout.buffer.flush()
    logger.info("Sent PYTHON_STARTED signal to Erlang")
    
    try:
        while True:
            cmd, payload = read_command()
            
            if cmd == 'EOF':
                stop_event.set()
                flush_event.set()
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
                stop_event.set()
                flush_event.set()
                break
            
            elif cmd == 'EVAL':
                try:
                    enqueue_eval(executor, pending, payload, batch_size, batch_timeout_ms, pending_lock, timer_ref, flush_event)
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
    
    # Clean shutdown: wait briefly for worker to drain
    stop_event.set()
    flush_event.set()
    worker.join(timeout=2.0)

if __name__ == "__main__":
    main()
