#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
python -m robot_print_monitor.app --config config/default_config.json --headless
