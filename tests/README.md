# PathLit-Agent Evaluation Suite

The scripts in this directory allow you to automatically evaluate the
PathLit agent against predefined conversational scenarios.

`run_eval.sh` is the main entry point — it rebuilds the evalset and then runs
full ADK evaluation.

---

## Files

| File | Purpose |
|------|---------|
| `conversation_scenarios.json` | Definition of evaluation scenarios (conversation flow, expected behavior). |
| `session_input.json`          | Base session metadata merged into every scenario. |
| `eval_config.json`            | ADK evaluation configuration (model, app, retries, limits, etc.). |
| `build_evalset.sh`            | Generates `pathlit_evalset.evalset.json` from scenarios + session input. |
| `run_eval.sh`                 | Rebuilds evalset and launches `adk eval` end-to-end. |

Generated output file (after build):
- `pathlit_evalset.evalset.json` → root-level evalset consumed by ADK.

---

## Run evaluation

```bash
bash pathlit/tests/run_eval.sh
