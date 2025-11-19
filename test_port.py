#!/usr/bin/env python3
import sys
import time

# Force unbuffered
sys.stdout.reconfigure(line_buffering=True)

print("TEST_START", flush=True)
time.sleep(0.5)
print("TEST_LINE_1", flush=True)
time.sleep(0.5)
print("TEST_LINE_2", flush=True)
time.sleep(0.5)
print("TEST_END", flush=True)

# Keep alive
while True:
    line = sys.stdin.readline()
    if not line:
        break
    print(f"ECHO {line.strip()}", flush=True)
