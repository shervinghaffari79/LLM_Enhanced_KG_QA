# Wiring the hybrid backend to the assistant-ui chat UI

Architecture (assistant-ui's standard LangGraph integration):

```
Browser (Next.js + assistant-ui useStreamRuntime)
   → /api/* proxy (Next.js route)
   → LangGraph server  (langgraph dev, :2024)
   → graph "hdqa_hybrid"  = hybrid/chat_graph.py:graph
   → our spokes: dialog / memory (tools) / HDQA / revisor / research / KG-ingest
```

The frontend needs no bespoke code — it speaks the LangGraph SDK protocol and our
graph is registered in `/langgraph.json`. The chat adapter (`hybrid/chat_graph.py`)
turns the hybrid system into a messages-based, one-turn-per-run graph:
profile-building questions stream one per turn (real human-in-the-loop, replacing
the batch `user_sim`); once the profile is complete the deterministic hub policy
(A1) runs plan → HDQA fan-out → revisor → (research / KG-ingest) → present.

## 1. Start the backend (LangGraph server)

The Homebrew `langgraph` binary is pinned to Python 3.9; invoke the 3.11 install
explicitly (needs `pip install "langgraph-cli[inmem]"` under 3.11, already done):

```bash
cd /Users/shervin/Downloads/KG_Enhanced_LLM
python3.11 -c "from langgraph_cli.cli import cli; cli()" dev --no-browser --port 2024
```

Verify (optional) — this is exactly what the browser does under the hood:

```bash
python3.11 - <<'PY'
from langgraph_sdk import get_sync_client
c = get_sync_client(url="http://127.0.0.1:2024")
tid = c.threads.create()["thread_id"]
for ch in c.runs.stream(tid, "hdqa_hybrid",
        input={"messages":[{"role":"user","content":"hi"}]}, stream_mode="messages"):
    print(ch.event)
PY
```

## 2. Start the frontend

The cloned `chatui/examples/*` and `chatui/templates/*` use `workspace:*` deps, so
they only install inside assistant-ui's pnpm monorepo. For a standalone app that
installs from npm, scaffold one and point it at our server:

```bash
npx assistant-ui@latest create my-hdqa-chat     # pick the LangGraph template
cd my-hdqa-chat
cat > .env.local <<'ENV'
LANGGRAPH_API_URL=http://localhost:2024
LANGCHAIN_API_KEY=
NEXT_PUBLIC_LANGGRAPH_ASSISTANT_ID=hdqa_hybrid
NEXT_PUBLIC_LANGGRAPH_API_URL=
ENV
npm run dev      # http://localhost:3000
```

`.env.local` files pre-filled with these values are already written into
`chatui/examples/with-langgraph/` and `chatui/templates/langchain/` if you prefer
to build the monorepo instead (`pnpm install && pnpm build` at the chatui root).

Only `NEXT_PUBLIC_LANGGRAPH_ASSISTANT_ID=hdqa_hybrid` and
`LANGGRAPH_API_URL=http://localhost:2024` matter — they bind the UI to our graph.

## Notes

- **Graph backend**: `GRAPH_BACKEND` in `.env` selects the store — `neo4j`
  (remote Citations sandbox + SPECTER2 vector index; current default) or
  `local` (NetworkX + JSON, self-populating from OpenAlex). On `neo4j`, HDQA
  retrieves directly from the pre-loaded graph; OpenAlex enrichment happens
  only when the Revisor routes to the Research Agent.
- Profile turns are fast (~15–25s each). The turn that completes the profile
  triggers the HDQA fan-out (`MAX_KG_QUERIES` × ~1.5–2 min on Neo4j, plus a
  possible Revisor→research cycle) — the UI streams the orchestration trace
  live, so the user watches stages land instead of a blank wait. Lower
  `MAX_KG_QUERIES` in `hybrid/config.py` for snappier demos.
- Memory store + persistent KG are process singletons in `chat_graph.py`; memory
  is per-thread (each new chat = new user), the KG is shared. On the local
  backend the KG survives restarts via `results/hybrid_kg.json`; on Neo4j
  persistence is the database itself.
- `OPENAI_API_KEY` and `NEO4J_*` credentials are read from `.env` by the server
  (declared in `langgraph.json`).
- `HF_HUB_OFFLINE=1` is recommended at server start once models are cached —
  Hugging Face HEAD checks otherwise add slow/flaky startup network calls.
