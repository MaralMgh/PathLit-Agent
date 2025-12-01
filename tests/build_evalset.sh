#!/bin/bash
set -e

echo "📦 Creating eval set..."

adk eval_set create pathlit pathlit_evalset 2>/dev/null || echo "(Eval set already exists)"

adk eval_set add_eval_case \
  pathlit pathlit_evalset \
  --scenarios_file pathlit/tests/conversation_scenarios.json \
  --session_input_file pathlit/tests/session_input.json

echo "✅ Eval set ready → pathlit_evalset"
