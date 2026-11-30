# AI Debate Room

A configurable multi-LLM debate platform: three models discuss a problem in one shared group chat, challenge each other, score each other and produce a final consensus.

> **Status: Phase 6 of 7.** Configuration, three provider adapters (OpenAI-compatible, Gemini, Ollama), the full debate flow, peer evaluation, the consensus report, a dark group-chat UI in Streamlit, a FastAPI server, cost estimates, budgets, logging and a metrics dashboard are built and tested with mock providers. Full documentation comes in Phase 7.

![Debate room in demo mode](screenshots/demo_debate.png)

![Metrics dashboard in demo mode](screenshots/demo_metrics.png)

*Screenshots are from demo mode: the replies are canned placeholder text, not real model output.*

## What is built so far

| Part | Where | Status |
| --- | --- | --- |
| JSON configuration (models, domains, personalities, debate settings) | `config/` | Done |
| Pydantic validation with readable errors | `src/models/configuration.py`, `src/config/config_loader.py` | Done, tested |
| Per-model input limit, output limit and temperature, with clamping | `models.json` → `limits`, `temperature`; `resolve_generation_settings()` | Done, tested |
| Chat limit (max turns per model) | `debate_settings.json` → `turn_limit`; `TurnCounter`, `plan_debate()` | Done, tested: rounds are fitted to the limit, extra turns go to follow-ups |
| Provider interface with timeouts and retries | `src/providers/base.py` | Done, tested |
| OpenAI-compatible provider (OpenAI, OpenRouter, Groq, LM Studio…) | `src/providers/openai_provider.py` | Done, tested with a fake HTTP layer; live call not yet run with a real key |
| Mock provider for tests | `src/providers/mock_provider.py` | Done |
| Gemini provider (REST, streaming, thinking tokens, safety blocks) | `src/providers/gemini_provider.py` | Done, tested with a fake HTTP layer; live call not yet run |
| Ollama provider (local, NDJSON streaming) | `src/providers/ollama_provider.py` | Done, tested with a fake HTTP layer; live call not yet run |
| Prompt templates in config | `config/prompts.json`, `src/prompts/prompt_manager.py` | Done, placeholders validated |
| Shared transcript, per-model view, input-limit trimming | `src/orchestration/conversation_manager.py` | Done, tested |
| Debate sessions (several kept at once) | `src/services/session_manager.py` | Done, tested |
| Debate setup + concurrent, independent opening arguments | `src/orchestration/debate_engine.py` | Done, tested with mock providers |
| Failed participant shown as an error, others continue, retry | `debate_engine.py` | Done, tested |
| Sequential debate rounds in a fixed speaking order | `debate_engine.run_rounds()` | Done, tested |
| Final positions (independent, each model's opening kept in view) | `debate_engine.run_final_positions()` | Done, tested |
| Follow-up messages to the whole group | `debate_engine.send_message()` | Done, tested |
| Stop: cancels running requests, nothing fabricated | all phases | Done, tested |
| Peer evaluation: each model scores the other two on 7 dimensions (JSON) | `src/orchestration/debate_evaluator.py`, `src/models/reports.py` | Done, tested |
| JSON validation with repair attempts; failures reported, never invented | `src/orchestration/structured_output.py` | Done, tested |
| Aggregated scores, ranking, most valuable contribution, winner (ties reported) | `aggregate_evaluations()` | Done, tested |
| Final consensus report (10 sections), genuine consensus vs moderator's view | `src/orchestration/consensus_engine.py` | Done, tested |
| Streamlit group-chat UI: sidebar settings, live typing and streaming, phase dividers, Stop, Retry, New debate, Clear, follow-ups, results tabs | `src/ui/` | Done; smoke-tested with `AppTest` and driven end to end in headless Chromium |
| Demo mode (no API keys, no network, clearly labelled replies) | `src/providers/demo_responder.py` | Done |
| FastAPI server with streamed events (Server-Sent Events) | `src/api/server.py` | Done, tested with `TestClient`; run live in demo mode |
| Every model call recorded (tokens, estimated cost, latency, time to first token, retries, errors) | `src/services/metrics.py` | Done, tested |
| Token budget and optional estimated-cost limit per debate | `debate_settings.json` → `reliability`; `DebateSession.budget_problem()` | Done, tested |
| Error handling: typed provider errors, retry count shown, unexpected errors contained to one model, cut-off replies flagged | `debate_engine.py`, evaluator, consensus | Done, tested |
| Logging: console + rotating file, text or JSON, API keys masked | `src/logging_config.py` | Done, tested |
| Metrics dashboard (UI), `/metrics` endpoints (API), summary table (CLI) | `src/ui/results_dashboard.py`, `src/api/server.py`, `src/main.py` | Done, tested |

## Setup

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then add your API key(s)
```

## Run the app

```bash
streamlit run src/ui/app.py
```

Open http://localhost:8501. With no API keys in `.env`, demo mode is switched on so you can try the interface; switch it off once keys are set. Pick a domain, prompt and three models in the sidebar (each with its own temperature, output and input limits), optionally turn on the chat limit, then type a topic. Click **Test connection** to check your keys with one tiny request per model.

While the models work, each one shows a typing bubble and its reply streams in. **Stop** cancels the requests in flight. A failed model shows a red bubble with **Retry**; the others carry on. When the debate ends, the results panel shows the peer-evaluation ranking, scores by dimension, feedback and token usage. Type in the box to send a follow-up to all three models. **New debate** keeps the current one under *Debates* in the sidebar; **Clear conversation** removes it.

## Run the API

```bash
uvicorn src.api.server:app --reload           # real providers (keys from .env)
DEBATE_ROOM_DEMO=1 uvicorn src.api.server:app # demo mode
```

Interactive docs at http://localhost:8000/docs.

| Method | Path | What it does |
| --- | --- | --- |
| GET | `/health` | Status and demo mode |
| GET | `/config` | Enabled models (with API key status), domains, templates, personalities, defaults |
| POST | `/debates` | Create a debate (body: the setup fields plus `topic`, optional `"demo": true`) |
| POST | `/debates/{id}/run` | Run the whole debate; streams events |
| POST | `/debates/{id}/messages` | Send a follow-up (`{"text": "..."}`); streams events |
| POST | `/debates/{id}/retry/{participant}` | Retry a failed turn; streams events |
| POST | `/debates/{id}/evaluation` | Run peer evaluation (if it was off); streams events |
| POST | `/debates/{id}/evaluation/retry/{participant}` | Retry a failed evaluation; streams events |
| POST | `/debates/{id}/consensus` | Run or re-run the consensus report; streams events |
| GET | `/debates`, `/debates/{id}` | List debates; full transcript, scores, consensus, tokens and estimated cost |
| GET | `/debates/{id}/metrics` | Per-model and per-phase calls, failures, retries, tokens, estimated cost, latency |
| GET | `/metrics` | Totals across all debates on this server, by model |
| DELETE | `/debates/{id}` | Close and remove a debate |

Streaming endpoints answer with `text/event-stream`: one `event: <type>` / `data: <json>` block per engine event (`phase_started`, `turn_started`, `token`, `turn_completed`, `turn_failed`, ...), ending with `event: done`. Closing the connection stops the step, like the Stop button. A step that cannot run (for example, running a debate twice) returns `409`.

```bash
ID=$(curl -s -X POST localhost:8000/debates -H 'content-type: application/json' \
  -d '{"domain_id":"general","model_ids":["gpt-4o-mini","gpt-4o","gemini-2.5-flash"],"rounds":2,"topic":"Is remote work better?"}' | jq -r .id)
curl -N -X POST localhost:8000/debates/$ID/run
curl -s localhost:8000/debates/$ID | jq .evaluation.standings
```

## Command line

```bash
python -m src.main check                  # validate config/ and show which API keys are missing
python -m src.main list                   # list enabled models, domains, personalities, chat limit
python -m src.main ping gpt-4o-mini       # one real streamed call; prints tokens and latency
python -m src.main ping gpt-4o-mini --no-stream
python -m src.main openings --mock --models gpt-4o-mini gpt-4o gemini-2.5-flash --topic "Your question"
python -m src.main openings --models gpt-4o-mini gpt-4o gemini-2.5-flash --topic "Your question" --domain telecom_networking
python -m src.main debate --mock --models gpt-4o-mini gpt-4o gemini-2.5-flash --topic "Your question" --rounds 3 --chat-limit 7 --follow-up "Make it cheaper"
python -m src.main debate --mock --models gpt-4o-mini gpt-4o gemini-2.5-flash --topic "Your question" --synthesis 2 --no-evaluation
python -m pytest                          # run the test suite (no API key or network needed)
```

## Costs, budgets and metrics

Every model call (debate turns, peer evaluations, the consensus report, failed calls too) is recorded with its tokens, latency, time to first token, attempts and error type. The **Metrics** tab under the chat, `GET /debates/{id}/metrics` and the end of `python -m src.main debate` all show the same numbers.

- **Estimated cost** = input tokens × `input_per_1m_usd` + output tokens × `output_per_1m_usd`, from `pricing` in `models.json`. It is an estimate, not your provider's bill: prices change, and when a provider does not report token usage the tokens are counted locally (marked "estimated"). A model with no `pricing` shows `n/a`, and the debate total is then a lower bound.
- **Budgets**: `reliability.max_total_tokens_per_debate` (default 200,000) and the optional `reliability.max_estimated_cost_usd_per_debate` (default off; also set per debate in the sidebar or with `"max_cost_usd"` / `--max-cost`). Both are checked before each call starts. Once a limit is reached, remaining turns, evaluations and the consensus report are shown as skipped with the reason. Calls that were already running finish, so the total can end slightly above the limit.
- **Retries**: rate limits, timeouts, outages and empty replies are retried with exponential backoff (`max_retries`, `retry_backoff_seconds`); a failure message says how many attempts were made. Bad API keys, unknown models and over-long requests are not retried.
- **Cut-off replies**: a reply that stopped at its output-token limit is marked in the chat and counted in the metrics.

## Logging

Logs go to the console; set these in `.env` to change that:

| Variable | Default | Meaning |
| --- | --- | --- |
| `DEBATE_ROOM_LOG_LEVEL` | `INFO` (CLI: `WARNING`) | `DEBUG`, `INFO`, `WARNING`, `ERROR` |
| `DEBATE_ROOM_LOG_FILE` | not set | Also write to this file, rotated at 2 MB, 3 kept (e.g. `logs/debate-room.log`) |
| `DEBATE_ROOM_LOG_FORMAT` | `text` | `json` for one JSON object per line |

Each model call logs its session, participant, phase, tokens, estimated cost, latency and attempts. Debate text is not logged. Before anything is written, values of environment variables named like `*_API_KEY`, `*TOKEN`, `*SECRET` and common key shapes (`sk-…`, `AIza…`, `Bearer …`, `?key=…`) are replaced with `***`, including inside error tracebacks.

## Configuration

Everything the app offers comes from `config/`. Adding a model, domain or personality is a JSON edit, not a code change. API keys are never stored in these files; each model names an environment variable in `api_key_env`.

- **`models.json`**: `providers` (adapter type, base URL, timeout, retries) and `models` (display name, provider model id, key variable, capabilities, limits, temperature range, optional pricing for cost estimates, avatar). Set `"enabled": false` to hide a model.
  - `limits.max_input_tokens`: how much conversation the model is sent per turn.
  - `limits.max_output_tokens`: default reply length; must be ≤ `max_output_tokens_cap`.
  - `temperature.default/min/max`: per-model default and allowed range.
  - `output_token_param`: `max_tokens` or `max_completion_tokens`, for models that need the newer parameter name.
- **`domains.json`**: domains with instructions, evaluation criteria and prompt templates. The `custom` domain lets users enter their own domain at debate time.
- **`personalities.json`**: debate personalities and the default assignment for the three participants.
- **`debate_settings.json`**: rounds, the chat limit (`turn_limit`), debate-wide overrides, phases, timeouts, retries, and the token and cost budgets (`reliability`).
- **`prompts.json`**: the system prompt, per-phase instructions and transcript labels, with `{placeholders}` checked at startup.

Setting precedence for each participant: the user's choice for that participant, then `generation_overrides`, then the model's defaults. Values outside a model's allowed range are clamped and the clamp is logged.

### Chat limit

With `turn_limit.enabled: true` and `max_turns_per_model: 5`, each model speaks at most 5 times per debate. Openings, rebuttals, final positions and follow-up replies count; peer evaluation and the consensus report do not (their tokens still count toward the debate's token budget). The engine reserves each model's opening and final position first, so with a limit of 5 a debate runs at most 3 rounds (1 + 3 + 1). If you ask for fewer rounds, the spare turns can be used for follow-up questions; once a model has used all its turns, its slot shows that it has reached the limit.

## How a debate runs

1. `DebateEngine.start_debate()` validates the domain, template, models, personalities, rounds and chat limit, resolves each participant's settings, builds one provider per participant (reporting missing API keys here) and creates a session holding the shared transcript.
2. `run_openings()` sends all three opening requests at once. Each model gets the same snapshot of the transcript (just the topic), so none can see another's opening. Replies are added to the transcript as they finish and reported as events (`turn_started`, `token`, `turn_completed`, `turn_failed`, `turn_skipped`).
3. If one model fails, its slot shows a clear error and the other two continue. `retry_turn()` re-runs it with the same context.
4. `run_rounds()` runs the planned rounds. In each round the models speak in order (Alpha, Beta, Gamma), and each sees the transcript as it stands when its turn starts, so it can respond to what was just said. If no one manages to reply in a round, the rounds end early instead of looping.
5. `run_final_positions()` asks all three for their final position at once, on the same transcript, so none anchors the others. Each model's own opening is always kept in its context so it can explain what changed.
6. `send_message()` adds a user follow-up; the models answer it in speaking order with the full debate as context. Starting a new debate keeps earlier sessions.
7. `run_peer_evaluation()` asks each model, at once, to score the other two from 1 to 10 on seven dimensions (set in `debate_settings.json` → `evaluation`) and name the most valuable contribution, as JSON. Replies are validated strictly: no self-scoring, every dimension present, scores in range. An invalid reply is sent back once for repair; if it still fails, that evaluator is reported as failed and left out. Scores are averaged with equal weight per evaluator, participants are ranked, and the winner is the top average (tie broken by most-valuable votes; a remaining tie is reported as a tie).
8. `run_consensus()` has the chosen synthesis participant (`synthesis_participant`) act as a neutral moderator and write the 10-part report from the transcript and all final positions. It does not see the peer scores, so the recommended solution is judged on its merits, not on who debated best. The report must say whether the group genuinely agreed (`consensus_status: full`) or whether the recommendation is the moderator's own judgement; claiming consensus without full agreement is rejected.
9. `run_debate()` runs steps 2, 4, 5, 7 and 8 in sequence (7 and 8 can be switched off). Stopping iteration at any point cancels the requests in flight and marks the session stopped.
10. Each model sees the shared transcript from its own point of view: its own replies as `assistant`, everyone else's as labelled `user` turns. Error notices are never shown to models. The oldest messages are dropped first when a model's `max_input_tokens` would be exceeded; the topic is always kept.

## Project layout

```
config/          JSON configuration
src/config/      configuration loader
src/models/      Pydantic config models and runtime schemas
src/providers/   provider interface, adapters, factory, mock
src/prompts/     prompt rendering from config/prompts.json
src/orchestration/  debate engine and conversation manager
src/services/    debate sessions, turn counter, call records and metrics
src/logging_config.py  logging setup with secret masking
src/ui/          Streamlit app: app.py (page), sidebar, chat timeline, results, theme, background runtime
src/api/         FastAPI server
tests/           pytest suite (mock providers only)
scripts/         live smoke test
```
