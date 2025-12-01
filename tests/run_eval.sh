#!/bin/bash
cd "$(dirname "$0")/../.."

bash pathlit/tests/build_evalset.sh

# ADK now sees pathlit as an agent project
adk eval pathlit pathlit_evalset \
  --config_file_path pathlit/tests/eval_config.json \
  --print_detailed_results
