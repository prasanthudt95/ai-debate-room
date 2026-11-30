# Architecture

AI Debate Room is one async Python engine with three thin front ends (a Streamlit UI, a FastAPI server and a CLI). Everything a user can choose (models, domains, personalities, prompts, limits) comes from JSON files in `config/`, validated at startup.

## Components

```mermaid
flowchart TB
    subgraph Frontends
        UI["Streamlit UI<br/>src/ui/"]
        API["FastAPI server<br/>src/api/server.py"]
        CLI["CLI<br/>src/main.py"]
    end

    subgraph Engine["Orchestration (src/orchestration/)"]
        DE["DebateEngine<br/>phases, turns, retries, budgets"]
        CM["ConversationManager<br/>per-model view, input trimming"]
        EV["DebateEvaluator<br/>peer scoring"]
        CE["ConsensusEngine<br/>final report"]
        SO["structured_output<br/>JSON parse + repair"]
    end

    subgraph State["Services (src/services/)"]
        SM["SessionManager / DebateSession<br/>transcript, turn counter, call records"]
        MT["metrics<br/>costs, latency, errors"]
    end

    subgraph Providers["Providers (src/providers/)"]
        PF["provider_factory"]
        BP["BaseProvider<br/>timeout, retry, backoff"]
        OA["OpenAI-compatible<br/>OpenAI, OpenRouter, ..."]
        GM["Gemini (REST)"]
        OL["Ollama (local)"]
        MK["Mock / demo"]
    end

    CFG[("config/*.json<br/>validated by Pydantic")]
    PM["PromptManager<br/>src/prompts/"]

    UI --> DE
    API --> DE
    CLI --> DE
    DE --> CM
    DE --> EV
    DE --> CE
    EV --> SO
    CE --> SO
    DE --> SM
    SM --> MT
    DE --> PF
    PF --> BP
    BP --> OA
    BP --> GM
    BP --> OL
    BP --> MK
    CFG --> DE
    CFG --> PF
    CFG --> PM
    PM --> CM
```

| Layer | Responsibility | Does not |
| --- | --- | --- |
| Front ends | Collect choices, show events, call engine methods | Contain debate logic |
| `DebateEngine` | Run phases in order, enforce the chat limit and budgets, turn provider failures into visible error messages | Know about HTTP, Streamlit or any vendor API |
| `ConversationManager` | Build each model's message list from the shared transcript; trim to `max_input_tokens` | Call models |
| `DebateEvaluator`, `ConsensusEngine` | Ask for JSON, validate it strictly, aggregate scores | Invent scores or consensus when a reply is invalid |
| `SessionManager` | Keep several debates in memory; each `DebateSession` holds the transcript, plan, counters, call records and results | Persist to disk (sessions live as long as the process) |
| Providers | One adapter per API family behind `BaseProvider.generate()` / `.stream()` | Retry by themselves; `BaseProvider` does that for all of them |

## How a debate runs

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant FE as UI / API / CLI
    participant E as DebateEngine
    participant A as Model Alpha
    participant B as Model Beta
    participant G as Model Gamma

    User->>FE: topic + settings
    FE->>E: start_debate(setup, topic)
    Note over E: validate choices, build providers,<br/>plan rounds within the chat limit
    FE->>E: run_debate(session)

    par Openings (same snapshot, independent)
        E->>A: opening
        E->>B: opening
        E->>G: opening
    end

    loop each planned round
        E->>A: rebuttal (sees everything so far)
        E->>B: rebuttal (sees Alpha's reply)
        E->>G: rebuttal (sees both)
    end

    par Final positions (same snapshot)
        E->>A: final position
        E->>B: final position
        E->>G: final position
    end

    par Peer evaluation (JSON)
        E->>A: score Beta and Gamma
        E->>B: score Alpha and Gamma
        E->>G: score Alpha and Beta
    end
    Note over E: validate, aggregate, rank

    E->>A: consensus report as neutral moderator (JSON, no scores shown)
    E-->>FE: DebateEvent stream (turn_started, token, turn_completed, ...)
    FE-->>User: live chat, results, metrics

    User->>FE: follow-up
    FE->>E: send_message(session, text)
    E->>A: reply
    E->>B: reply
    E->>G: reply
```

Why this order:

- **Openings and final positions run in parallel on one snapshot.** No model can anchor on another's opening or final answer, and it is three times faster.
- **Rounds run in a fixed speaking order.** A debate needs each speaker to answer what was just said; sequential turns make that possible and keep the transcript readable.
- **The moderator does not see the peer scores.** The recommended solution is judged on its merits, not on who debated best.

## Session lifecycle

```mermaid
stateDiagram-v2
    [*] --> created: start_debate
    created --> running: run_openings
    running --> openings_done
    openings_done --> running: run_rounds
    running --> rounds_done
    rounds_done --> running: run_final_positions
    running --> completed
    completed --> running: evaluation / consensus / follow-up / retry
    running --> stopped: Stop, closed stream or crash
    stopped --> running: follow-up / retry
    completed --> closed: Clear conversation / DELETE
    stopped --> closed
```

Each engine method checks the status it needs, so calling steps out of order (for example running a debate twice) fails with a clear message (HTTP 409 in the API) instead of corrupting the transcript.

## Events, not callbacks

Every engine method is an async generator of `DebateEvent`s (`phase_started`, `turn_started`, `token`, `turn_completed`, `turn_failed`, `turn_skipped`, `phase_completed`). Each front end consumes the same stream:

- **Streamlit** runs the generator on a long-lived asyncio loop in a background thread (`src/ui/runtime.py`). The page polls a `DebateJob` every 0.2 s for who is typing and the partial text, because Streamlit re-runs the whole script on each interaction and cannot hold an `await` open.
- **FastAPI** forwards events as Server-Sent Events. It reads the first event before answering, so a step that cannot start returns a normal error status rather than a broken stream.
- **CLI** prints them.

**Stop** cancels the consumer task. Every nested generator is wrapped in `contextlib.aclosing`, so cancellation reaches the HTTP requests in flight; the session is marked `stopped` and nothing is fabricated for unfinished turns.

## What each model sees

The transcript is shared, but each model gets its own view of it (`ConversationManager.build_messages`):

1. A system prompt with its name, personality, domain instructions and the prompt template.
2. Its own earlier replies as `assistant` messages; everyone else's (and the user's) as `user` messages labelled with the speaker's name.
3. The instruction for the current phase.

If that exceeds the participant's `max_input_tokens`, the oldest messages are dropped first and a "[N earlier message(s) omitted]" marker is inserted. The topic and the model's own opening are always kept. Error and "skipped" notices are never shown to models. Token counts for trimming are estimated (about 4 characters per token).

## Reliability

| Concern | How it is handled |
| --- | --- |
| Slow or stuck provider | `asyncio.wait_for` per request; for streams, per chunk, so long replies that keep producing text are not cut off |
| Transient errors (rate limit, timeout, 5xx, empty reply) | Retried with exponential backoff, honouring `Retry-After`. A stream is retried only if no text has been shown yet |
| Permanent errors (bad key, unknown model, request too long) | Not retried; shown in that model's bubble with a plain-language message and the error type |
| One model fails | Its bubble shows the error with **Retry** (same context as the first try); the other two continue |
| A bug in one adapter | Caught per turn, logged with a traceback, shown as "unexpected error"; other models continue |
| Invalid JSON in reports | Sent back once for repair; if still invalid, that evaluator is reported as failed and left out of the scores |
| Runaway cost | Token budget and optional estimated-cost limit, checked before every call |
| Runaway loops | Every phase is bounded (rounds, chat limit, budgets); a round in which nobody replies ends the rounds early |
| Secrets in logs | A logging filter masks key-shaped strings and the values of `*_API_KEY`/`*TOKEN`/`*SECRET` variables |

## Design decisions

- **No LangChain or LangGraph.** The flow is a short, explicit sequence of async steps; a framework would hide the parts that matter here (concurrency, cancellation, per-model context). The provider interface is two methods.
- **Strict JSON config.** Unknown keys are errors and every problem is reported at once, file → location → message, so a typo is caught at startup rather than silently ignored.
- **In-memory sessions.** Simple and enough for a demo or a single user. Persistence (SQLite or Postgres) would sit behind `SessionManager` without touching the engine.
- **Estimated costs only.** Providers do not return prices, so costs are tokens × configured prices, always labelled as estimates.
- **Same engine everywhere.** The UI calls it in-process; the API wraps it. There is one implementation of the debate rules to test.

## Testing

`pytest` runs the whole suite in a few seconds with no API keys and no network:

- Providers are tested against fake HTTP transports (OpenAI SDK, Gemini REST, Ollama NDJSON), including errors, retries, streaming and usage reporting.
- The engine is tested with scripted mock providers: concurrency, speaking order, the chat limit, budgets, Stop, retries, evaluation and consensus validation.
- The API is tested with FastAPI's `TestClient`; the Streamlit page with Streamlit's `AppTest`.
- Live calls are a separate manual step: `python scripts/smoke_test.py <model-id>`.
