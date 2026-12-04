#!/usr/bin/env bash
# Wrapper used by start_queue.ps1: runs the queue and appends all output to results_rest.log
cd "$(dirname "$0")"
export PATH="/usr/bin:$PATH"
bash run_rest.sh >> results_rest.log 2>&1
