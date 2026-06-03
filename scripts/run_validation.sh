#!/usr/bin/env bash
set -euo pipefail
python -m robot_print_monitor.validate --videos validation_videos --config config/default_config.json --output logs/validation
