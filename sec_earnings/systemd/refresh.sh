#!/bin/bash
set -euo pipefail
cd "$COLLECTOR"
# Resolve the active immutable consumer once per invocation. Never run from
# a development checkout or import broker state into the collection process.
consumer=$(systemctl --user show "$CONSUMER_UNIT" --property=WorkingDirectory --value)
test -f "$consumer/scripts/build_momentum_earnings.py"
exec "$COLLECTOR_PYTHON" -m sec_earnings.monthly \
  --seed "$SEED" --work "$WORK" --database "$DATABASE" \
  --consumer "$consumer" --python "$CONSUMER_PYTHON" --output "$OUTPUT" "$@"
