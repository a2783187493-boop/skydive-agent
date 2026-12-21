#!/usr/bin/env python3
"""run_eval.py with the Round-5 hard suite (HARD_TASKS_20261221) as the task list."""
import run_eval
from HARD_TASKS_20261221 import HARD_TASKS, HARD_TASK_BY_ID

run_eval.TASKS = HARD_TASKS          # rebind the globals run_eval.main() reads
run_eval.TASK_BY_ID = HARD_TASK_BY_ID

if __name__ == "__main__":
    run_eval.main()