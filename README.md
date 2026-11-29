# AI Debate Room

A configurable multi-LLM debate platform: three models discuss a problem in one shared group chat, challenge each other, score each other and produce a final consensus.

> **Status: Phase 2 of 7.** Configuration, three provider adapters (OpenAI-compatible, Gemini, Ollama), the shared transcript, debate sessions and concurrent opening arguments are built and tested. Debate rounds, evaluation and the chat UI come in later phases. Full documentation arrives in Phase 7.

## What is built so far

| Part | Where | Status |
| --- | --- | --- |
| JSON configuration (models, domains, personalities, debate settings) | `config/` | Done |
| Pydantic validation with readable errors | `src/models/configuration.py`, `src/config/config_loader.py` | Done, tested |
| Per-model input limit, output limit and temperature, with clamping | `models.json` → `limits`, `temperature`; `resolve_generation_settings()` | Done, tested |
| Chat limit (max turns per model) | `debate_settings.json` → `turn_limit`; `TurnCounter` | Enforced per turn, tested; round planning around the limit in Phase 3 |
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

## Setup

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # then add your API key(s)
```

## Commands

```bash
python -m src.main check                  # validate config/ and show which API keys are missing
python -m src.main list                   # list enabled models, domains, personalities, chat limit
python -m src.main ping gpt-4o-mini       # one real streamed call; prints tokens and latency
python -m src.main ping gpt-4o-mini --no-stream
python -m src.main openings --mock --models gpt-4o-mini gpt-4o gemini-2.5-flash --topic "Your question"
python -m src.main openings --models gpt-4o-mini gpt-4o gemini-2.5-flash --topic "Your question" --domain telecom_networking
python -m pytest                          # run the test suite (no API key or network needed)
```

## Configuration

Everything the app offers comes from `config/`. Adding a model, domain or personality is a JSON edit, not a code change. API keys are never stored in these files; each model names an environment variable in `api_key_env`.

- **`models.json`**: `providers` (adapter type, base URL, timeout, retries) and `models` (display name, provider model id, key variable, capabilities, limits, temperature range, optional pricing for cost estimates, avatar). Set `"enabled": false` to hide a model.
  - `limits.max_input_tokens`: how much conversation the model is sent per turn.
  - `limits.max_output_tokens`: default reply length; must be ≤ `max_output_tokens_cap`.
  - `temperature.default/min/max`: per-model default and allowed range.
  - `output_token_param`: `max_tokens` or `max_completion_tokens`, for models that need the newer parameter name.
- **`domains.json`**: domains with instructions, evaluation criteria and prompt templates. The `custom` domain lets users enter their own domain at debate time.
- **`personalities.json`**: debate personalities and the default assignment for the three participants.
- **`debate_settings.json`**: rounds, the chat limit (`turn_limit`), debate-wide overrides, phases, timeouts and retries.
- **`prompts.json`**: the system prompt, per-phase instructions and transcript labels, with `{placeholders}` checked at startup.

Setting precedence for each participant: the user's choice for that participant, then `generation_overrides`, then the model's defaults. Values outside a model's allowed range are clamped and the clamp is logged.

### Chat limit

With `turn_limit.enabled: true` and `max_turns_per_model: 5`, each model speaks at most 5 times per debate. Openings, rebuttals, final positions and follow-up replies count; peer evaluation and the consensus report do not.

## How a debate starts (Phase 2)

1. `DebateEngine.start_debate()` validates the domain, template, models, personalities, rounds and chat limit, resolves each participant's settings, builds one provider per participant (reporting missing API keys here) and creates a session holding the shared transcript.
2. `run_openings()` sends all three opening requests at once. Each model gets the same snapshot of the transcript (just the topic), so none can see another's opening. Replies are added to the transcript as they finish and reported as events (`turn_started`, `token`, `turn_completed`, `turn_failed`, `turn_skipped`).
3. If one model fails, its slot shows a clear error and the other two continue. `retry_turn()` re-runs it with the same context.
4. Each model sees the shared transcript from its own point of view: its own replies as `assistant`, everyone else's as labelled `user` turns. Error notices are never shown to models. The oldest messages are dropped first when a model's `max_input_tokens` would be exceeded; the topic is always kept.

## Project layout

```
config/          JSON configuration
src/config/      configuration loader
src/models/      Pydantic config models and runtime schemas
src/providers/   provider interface, adapters, factory, mock
src/prompts/     prompt rendering from config/prompts.json
src/orchestration/  debate engine and conversation manager
src/services/    debate sessions and turn counter
src/api, src/ui  later phases
tests/           pytest suite (mock providers only)
scripts/         live smoke test
```
