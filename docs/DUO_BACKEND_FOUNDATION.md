# Duo V1 — Independent Backend Foundation

## Scope

This increment adds application-layer building blocks that can be developed and
tested without Manus's local worktree, a trained Duo checkpoint, an HTTP server,
external credentials, or a deployment.

It intentionally does **not** implement the model inference adapter, chat
orchestration loop, HTTP/API server, frontend, authentication, public hosting,
or deployment. Those remain separate integration steps.

## Package map

- `duo_runtime/contracts.py`: framework-neutral message and tool-result contracts.
- `duo_runtime/calculator.py`: restricted arithmetic parser; no `eval`, `exec`,
  imports, attribute access, or arbitrary Python execution.
- `duo_runtime/store.py`: versioned SQLite persistence for conversations,
  bounded message history, tasks, and notes.
- `duo_runtime/tools.py`: explicit allowlist connecting calculator, tasks,
  and notes to the store.
- `tests/test_duo_runtime_foundation.py`: standard-library acceptance tests.

## Safety and correctness boundaries

- The model is not trusted to execute code or access the database directly.
- Tool names must exist in the registry; unknown tools fail closed.
- The tool layer reports success only after the corresponding operation returns.
- Destructive conversation/task/note deletion requires an explicit confirmation
  flag at the repository boundary. No delete tool is exposed in this increment.
- SQLite values are parameterized; message history is bounded.
- No external network, filesystem browsing, shell, Python execution, or secrets
  access is provided to tools.
- This is a single-user local V1 store, not a multi-user database design.

## Run tests

```sh
python -m unittest discover -s tests -p 'test_duo_runtime_foundation.py' -v
```

The test suite has been authored but must be run in a Python environment before
this increment is marked verified. GitHub file creation alone is not test evidence.

## Integration seam for later work

The future chat runtime can depend on `SQLiteStore` and `ToolRegistry` through
these stable contracts. A later API/server can expose only selected runtime
operations. The future brain adapter should return text and metadata; it must
not own task persistence or tool execution.

## Deferred to Manus / later integration

1. Reconcile Manus's actual local worktree before integrating any of its changes.
2. Add the chat runtime and fake brain adapter.
3. Connect runtime calls to the allowlisted registry.
4. Add confirmation workflow for destructive tools.
5. Implement and test the local-only HTTP API.
6. Build the DDAMS-styled ChatGPT-inspired client against the stable API.
7. Connect a real Duo checkpoint only after provenance and inference readiness.
