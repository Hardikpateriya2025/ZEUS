# ZEUS Day 3 — Agent Intelligence v0.9.0

This upgrade adds a guarded agent planner and a small local tool registry while preserving the existing v0.8.0 chat, SQLite memories, semantic search, and knowledge-base APIs.

## Included tools
- `get_datetime` — local server date/time
- `calculate` — basic arithmetic using a restricted AST evaluator (no `eval`)
- `search_knowledge` — searches existing ZEUS memories and document chunks
- `create_note` — creates a `.txt` note only inside `ZEUS/agent_workspace`

Every plan requires explicit approval before execution. There is no shell execution, arbitrary code execution, file deletion, browser access, email, or unrestricted filesystem access.

## Install
1. Stop FastAPI with Ctrl+C.
2. Extract this ZIP into `~/ZEUS` so the folder `zeus-day3-agent` appears inside it.
3. In Terminal run:

```bash
cd ~/ZEUS
bash zeus-day3-agent/install.sh
```

4. Restart FastAPI using your normal command.
5. Verify `curl -s http://127.0.0.1:8000/api/info` and `curl -s http://127.0.0.1:8000/api/agent/tools`.

The installer backs up `app.py` with a timestamp. It does not replace or delete `zeus_memory.db`. The new SQLite tables are created automatically at startup. No additional Python packages are required.
