# AI Debate Room

A configurable multi-LLM debate platform: three models discuss a problem in one shared group chat, challenge each other, score each other and produce a final consensus.

> **Status: Phase 4 of 7.** Configuration, three provider adapters (OpenAI-compatible, Gemini, Ollama), the full debate flow (openings, rounds, final positions, follow-ups, chat limit), peer evaluation with ranking, and the final consensus report are built and tested with mock providers. The chat UI comes in Phase 5. Full documentation arrives in Phase 7.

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
python -m src.main debate --mock --models gpt-4o-mini gpt-4o gemini-2.5-flash --topic "Your question" --rounds 3 --chat-limit 7 --follow-up "Make it cheaper"
python -m src.main debate --mock --models gpt-4o-mini gpt-4o gemini-2.5-flash --topic "Your question" --synthesis 2 --no-evaluation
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
src/services/    debate sessions and turn counter
src/api, src/ui  later phases
tests/           pytest suite (mock providers only)
scripts/         live smoke test
```
