# DUO Chatbot V1 — Architecture Proposal

**Status:** Proposal only. No chatbot runtime, memory store, tools, or serving API is implemented by this document.

## Product goal

Build a small, dependable local-first chatbot that can converse and perform a few bounded tasks. Improve it incrementally. Do not make a large-model upgrade a prerequisite for a useful first product.

Keep Duo v0 as the existing language-model component. The application must not pretend that the current 124,928-parameter model is already a capable general-purpose assistant. Until a suitable trained checkpoint is available and evaluated, the model adapter must report its limitations and the task layer must remain independently testable.

## Existing repository facts

The inspected feature branch is `feat/reusable-training-evaluation` at commit `87d7c43e7021e3bbc76da32c0a735936fffef5bf`.

The committed source contains:
- `brain/model/DuoTransformer`, a small decoder-only Transformer.
- `brain/tokenizer/ByteTokenizer`, UTF-8 byte tokenizer with vocabulary size 260.
- Reusable synthetic-test-oriented training, resume, evaluation and bounded greedy token generation.
- Empty/reserved package locations for `brain/inference`, `brain/memory`, and `brain/agent`.
- An `api` package with only its initializer; no working serving API is present in this inspected commit.

This is a GitHub snapshot audit. It cannot reveal Manus's uncommitted local worktree. Earlier reported local changes must be reconciled separately before anyone claims they have been handed off.

## Design principles

1. **Small steps:** ship and test one useful capability at a time.
2. **Truthful execution:** a model response is not proof that a task ran. Only a successful tool result may be described as completed.
3. **Brain/tool separation:** language generation proposes or explains; deterministic application code validates and executes tasks.
4. **Local-first:** initial API binds to loopback only. No public deployment or remote access in V1.
5. **Least privilege:** tools expose narrow operations, validate every argument, and have no arbitrary shell, filesystem, network, or Python execution.
6. **Explicit persistence:** store only conversation and task data required by the product; define deletion and retention behavior.
7. **Duo v0 remains intact:** no architecture replacement, checkpoint migration, or training is part of the first chatbot milestone.
8. **Test without a trained model:** use a deterministic fake brain adapter in runtime/tool tests. This verifies application behavior, not model intelligence.

## Proposed component architecture

```text
Client (initial CLI; UI later)
        |
        v
Duo API (local-only HTTP boundary; later milestone)
        |
        v
Duo Chat Runtime
  |       |          |
  v       v          v
Brain   Tool Router  Conversation Store
Adapter    |
  |        +--> Calculator
  |        +--> To-do operations
  |        +--> Notes operations
  |
Duo v0 generation (optional adapter; checkpoint required)
```

### 1. Brain adapter

Create a narrow interface rather than letting the runtime import model internals everywhere.

Proposed responsibilities:
- Accept a bounded message plus a bounded conversation context.
- Return generated text and metadata such as model/checkpoint identity.
- Apply explicit input/output token limits and time/resource bounds.
- Return a clear unavailable/not-ready result if no eligible checkpoint exists.
- Never execute tools or write persistent data itself.

For tests, provide a fake adapter with deterministic responses. The fake adapter must be clearly labelled test-only and must never be scored as Duo capability.

### 2. Chat runtime

Own the conversation lifecycle:
- Validate message shape, size and conversation identifier.
- Load the bounded recent conversation history.
- Determine whether a request is a direct supported tool command or ordinary chat.
- For model-mediated tool selection in a future phase, validate a strict structured tool-call schema before execution.
- Call the brain adapter for ordinary chat when it is available.
- Persist user and assistant messages only after the relevant operation succeeds.
- Return structured results, errors and pending confirmations.

Do not rely on fragile keyword matching as a general natural-language understanding system. The first release may use explicit command forms and a small, transparent router; ambiguous requests should ask for clarification rather than guess.

### 3. Tool registry and execution

Use an allowlisted registry of named tools with typed input schemas, permission levels, and deterministic result objects. No dynamic imports or model-generated code execution.

Initial tools:

| Tool | V1 operations | Safety behavior |
|---|---|---|
| Calculator | Evaluate arithmetic expressions | Parse a restricted arithmetic grammar; never use `eval` or `exec`; bound expression length and numeric size |
| To-do | Create, list, complete, delete tasks | Validate IDs; confirm deletion; scope records to the local user |
| Notes | Create, list, retrieve, edit, delete notes | Confirm destructive deletion; enforce size limits; no arbitrary file paths |

Tool result contract:
- `status`: success, needs_confirmation, or error.
- `tool_name`: registered tool identifier.
- `result`: typed structured payload.
- `display_message`: user-facing description derived from the actual result.
- `operation_id`: stable identifier for auditing/idempotency where needed.

The runtime may say a task is complete only after receiving `status=success` from the tool. If confirmation is needed, no mutation occurs until the user confirms.

### 4. Memory and persistence

Separate short-lived conversation context from durable application records.

Recommended first persistence choice: Python standard-library SQLite, subject to checking the existing runtime environment and approval before implementation.

Suggested logical records:
- `conversations`: ID, created_at, updated_at.
- `messages`: ID, conversation_id, role, content, created_at, sequence.
- `tasks`: ID, title, details, status, created_at, updated_at, completed_at.
- `notes`: ID, title, content, created_at, updated_at.

Use parameterized SQL, schema versioning, transactions, bounded message history and explicit ownership/scope. Do not store secrets. Provide a deletion path for conversations, notes and tasks. Durable profile memory, embeddings, vector databases and cross-user memory are out of scope for V1.

### 5. API boundary

Do not build the HTTP API in the first implementation milestone. First stabilize runtime contracts behind a CLI.

When the API milestone is approved, prefer a small local-only interface:
- `GET /health`
- `POST /v1/conversations`
- `GET /v1/conversations/{id}`
- `POST /v1/conversations/{id}/messages`
- `GET /v1/tasks`
- `GET /v1/notes`

Bind to `127.0.0.1` only. Validate request bodies, cap payload sizes, return structured errors, and never expose a public listener by default. Do not add a web framework dependency without approval. Authentication, remote access and production hosting require a separate security design and explicit authorization.

## Incremental delivery plan

### Milestone 0 — Handoff reconciliation (before implementation)
- Ask Manus to inspect its actual current worktree.
- Preserve all existing modified and untracked files.
- Identify which of the seven reported mission files differ from the pushed commit.
- Produce a file-level diff/patch and local test evidence.
- Isolate only the approved seven-file mission changes in a clean worktree or equivalent.
- Do not commit unrelated files. If isolation is unsafe, leave the workspace untouched and provide the patch.
- Compare the isolated result against the GitHub branch before publishing.

### Milestone 1 — Runtime contract and CLI shell
- Define message, conversation, error and brain-adapter interfaces.
- Add a CLI loop with clean exit and bounded input.
- Use a deterministic fake brain in tests.
- No persistence, tools, HTTP server or model training yet.
- Acceptance: conversation lifecycle tests, input validation, graceful error behavior, no false task-completion claims.

### Milestone 2 — Calculator tool
- Add a restricted arithmetic parser and allowlisted tool registry.
- Test valid expressions, malformed expressions, division by zero, oversized input and prohibited syntax.
- Acceptance: tool returns exact results; no arbitrary code execution.

### Milestone 3 — To-do and notes with SQLite
- Add schema migrations and repository functions.
- Add create/list/complete/retrieve/edit operations.
- Require confirmation for destructive deletion.
- Test persistence across process restarts, invalid IDs, transaction rollback and deletion.
- Acceptance: task and note actions are actual database operations, not generated claims.

### Milestone 4 — Conversation persistence and context
- Persist messages and conversation IDs.
- Load only a bounded recent context window.
- Test ordering, isolation between conversations, deletion and context truncation.
- Acceptance: prior messages are included only in the correct conversation and within explicit limits.

### Milestone 5 — Connect eligible Duo checkpoint
- Only after a legitimate checkpoint and provenance are available.
- Implement the real brain adapter around existing inference.
- Compare its outputs with the fake adapter contract.
- Keep tools deterministic and independently permissioned.
- Do not claim capability without a separate benchmark.

### Milestone 6 — Local API and UI
- Add the loopback-only API after runtime contracts are stable.
- Add a simple chat UI only after API acceptance tests pass.
- Public hosting is a separate future decision and is not authorized by this proposal.

## Security and reliability requirements

- No arbitrary shell, Python, SQL, path or network tool.
- No tool execution based solely on unvalidated free-form model text.
- Validate all IDs and payload sizes.
- Use parameterized database queries.
- Use transactions for state changes.
- Require confirmation for destructive operations.
- Make repeated requests safe where practical through operation IDs/idempotency.
- Keep local data permissions restrictive and document backup/deletion behavior.
- Log operation metadata without storing secrets or unnecessary message contents.
- Fail closed when persistence or tool validation fails.
- Never report a task as complete until its persisted state is verified.

## Explicit non-goals

- No DUO 2.0 architecture replacement.
- No new model training or dataset acquisition.
- No provider API dependency.
- No autonomous browser, email, payment or external-account actions.
- No arbitrary code execution.
- No public deployment, remote access or multi-user service.
- No claim that the chatbot or current model is already implemented or conversationally capable.

## First implementation recommendation

Start with **Milestone 1: runtime contract and CLI shell**, but only after Manus's local worktree has been reconciled safely. It is the smallest useful foundation: it establishes the conversation loop and interfaces without coupling task execution to an unproven language model. Then add the calculator as the first real tool.
