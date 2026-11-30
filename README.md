# AI Debate Room

**Three language models debate your question in one group chat, challenge each other, score each other, and write a final consensus report.**

Pick a domain and three models (OpenAI, Gemini, OpenRouter, local Ollama, or anything OpenAI-compatible), give each a personality, and ask a question. The models give independent opening arguments, argue over several rounds, state final positions, rate each other's performance, and one of them, acting as a neutral moderator, writes a structured recommendation that separates genuine agreement from its own judgement. You can join in with follow-up questions at any time.

![Debate room in demo mode](screenshots/demo_debate.png)

*Screenshots are from demo mode: the replies are placeholder text, not real model output.*

## Features

- **One shared timeline** with a coloured avatar per model, provider and model name on each reply, timestamps, live typing indicators and streamed text.
- **A real debate flow**: parallel independent openings → sequential rebuttal rounds → parallel final positions → peer evaluation → consensus report. Follow-ups go to the whole group.
- **Per-model control** of temperature, output-token limit and input-token limit, plus a **chat limit** ("each model speaks at most N times").
- **Peer evaluation** on seven dimensions (no self-scoring), aggregated into a ranking with ties reported honestly.
- **Consensus report** in ten sections: agreements, disagreements, strongest arguments, risks, confidence, and whether the consensus is genuine.
- **Honest failure handling**: a failed model shows a clear error with **Retry**, the others continue, and nothing is fabricated. **Stop** cancels requests in flight.
- **Cost and token tracking**: estimated cost per reply and per debate, a token budget and optional cost limit, and a metrics dashboard.
- **Everything is configured in JSON**: models, providers, domains, prompt templates, personalities, prompts and limits. Add a model without touching code.
- **Three ways in**: Streamlit UI, FastAPI server with streamed events, and a CLI.
- **Demo mode** to try the whole interface without API keys.
- **190 tests** that run in seconds with no keys and no network.

| Results: ranking, scores, feedback | Metrics: tokens, cost, latency |
| --- | --- |
| ![Results panel](screenshots/demo_results.png) | ![Metrics dashboard](screenshots/demo_metrics.png) |

## Quick start

Requires Python 3.11 or newer.

```bash
git clone <your-repo-url> ai-debate-room
cd ai-debate-room
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run src/ui/app.py
```

Open http://localhost:8501. Without API keys, demo mode is on: click the example topic to watch a full debate.

To use real models:

```bash
cp .env.example .env               # then add the key(s) you have
python -m src.main check           # shows which keys are still missing
python -m src.main ping gpt-4o-mini
```

Turn off demo mode in the sidebar, click **Test connection**, and start a debate. You only need keys for the models you select.

## How it works

```mermaid
flowchart LR
    T([Your question]) --> O["Openings<br/>all 3 in parallel,<br/>independent"]
    O --> R["Debate rounds<br/>Alpha → Beta → Gamma,<br/>each answers the others"]
    R --> F["Final positions<br/>all 3 in parallel"]
    F --> E["Peer evaluation<br/>each scores the other two"]
    E --> C["Consensus report<br/>neutral moderator"]
    C --> U([Follow-ups to the group])
    U -.-> U
```

- Openings and final positions are generated from the same snapshot, so no model can copy or anchor on another.
- In each round, models speak in order and see everything said so far.
- Each model sees its own earlier replies as its own and the others' as labelled messages; long debates are trimmed to each model's input limit, oldest first, always keeping the question and the model's own opening.
- Peer scores rate debating performance only. The moderator writing the consensus report does not see them, so the recommendation is judged on its merits. If the models did not fully agree, the report says the recommendation is the moderator's own view.

More in **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**: component diagram, sequence diagram, session states, cancellation, reliability and design decisions.

## Using the app

**Sidebar**: demo mode; domain and debate prompt (or a custom domain); for each of the three participants a model, a personality and limits (temperature, max output tokens, max input tokens); number of rounds; chat limit; cost limit; streaming; peer evaluation and consensus on or off; who writes the report; API key status.

**Chat**: type a topic to start. While the models work you see who is thinking and their replies stream in. **Stop** cancels; a failed reply shows **Retry**; **New debate** keeps the old one under *Debates* in the sidebar; **Clear conversation** removes it. After the debate, type to ask the whole group a follow-up.

**Results**: Ranking (winner, most valuable contribution, average scores), Scores by dimension, Feedback (strengths, weaknesses, each evaluator's reasoning) and Metrics (tokens, estimated cost, budget use, calls, retries, failures, latency per model and tokens per phase).

### Chat limit

With a limit of 5, each model speaks at most 5 times in the debate. Openings and final positions are reserved first, so at most 3 rounds fit (1 + 3 + 1); spare turns are left for follow-ups. Peer evaluation and the consensus report do not count toward the limit, but do count toward tokens and cost.

### Costs

Costs are **estimates**: token counts × the prices in `config/models.json`. They are not your provider's bill. The token budget (default 200,000 per debate) and the optional cost limit are checked before each model call; once reached, remaining turns are shown as skipped with the reason.

## API and CLI

```bash
uvicorn src.api.server:app --reload            # http://localhost:8000/docs
DEBATE_ROOM_DEMO=1 uvicorn src.api.server:app  # demo mode
```

Create a debate with `POST /debates`, run it with `POST /debates/{id}/run` (Server-Sent Events: one event per token, turn and phase), send follow-ups, retry failures, and read results and metrics. See **[docs/API.md](docs/API.md)**.

```bash
python -m src.main debate --mock --models gpt-4o-mini gpt-4o gemini-2.5-flash \
    --topic "Should we adopt microservices?" --domain software_engineering --rounds 2 \
    --chat-limit 6 --follow-up "What would change for a team of five?"
python -m src.main --help
```

`--mock` uses demo replies; drop it to call the real models.

## Configuration

All choices come from `config/*.json`, validated strictly at startup (a typo is an error, not silently ignored):

| File | Contents |
| --- | --- |
| `models.json` | Providers (type, URL, timeout, retries) and models (provider model id, API key variable, capabilities, limits, temperature range, pricing, avatar) |
| `domains.json` | Eight domains with instructions, evaluation criteria and prompt templates, plus a custom domain |
| `personalities.json` | Technical Analyst, Critical Challenger, Creative Innovator, and the default assignment |
| `debate_settings.json` | Rounds, chat limit, overrides, phases, timeouts, retries, budgets, evaluation dimensions |
| `prompts.json` | Every prompt the models see, with `{placeholders}` checked at startup |

API keys live only in `.env` (never in JSON, never committed). Field-by-field reference and how to add a model, domain or local Ollama model: **[docs/CONFIGURATION.md](docs/CONFIGURATION.md)**.

Logging goes to the console; set `DEBATE_ROOM_LOG_FILE` for a rotating log file and `DEBATE_ROOM_LOG_FORMAT=json` for JSON lines. API keys are masked in all log output.

## Testing

```bash
python -m pytest
```

The suite uses mock providers and fake HTTP transports: no API keys, no network, a few seconds. It covers configuration validation, all three provider adapters (errors, retries, streaming, usage), debate flow and ordering, the chat limit, budgets, Stop and retry, peer evaluation and consensus validation, cost and metrics, log redaction, the API (`TestClient`) and the Streamlit page (`AppTest`). GitHub Actions runs it on Python 3.11, 3.12 and 3.13 (`.github/workflows/tests.yml`).

A live check against a real provider (uses your key, costs a fraction of a cent):

```bash
python scripts/smoke_test.py gpt-4o-mini
```

## Project layout

```
config/                 JSON configuration
src/
  config/               configuration loader
  models/               Pydantic models: config, runtime schemas, report formats
  providers/            BaseProvider (timeouts, retries), OpenAI-compatible, Gemini, Ollama, mock/demo, factory
  prompts/              prompt rendering from config/prompts.json
  orchestration/        debate engine, conversation views, peer evaluator, consensus engine, JSON repair
  services/             debate sessions, turn counter, call records and metrics
  ui/                   Streamlit app: page, sidebar, chat timeline, results, theme, background runtime
  api/                  FastAPI server
  logging_config.py     logging setup with secret masking
  main.py               CLI
tests/                  pytest suite (no keys, no network)
docs/                   architecture, configuration and API references
scripts/smoke_test.py   live call to one model
```

## Limitations

- Debates are kept in memory and are lost when the app restarts.
- Token counts are estimated (about 4 characters per token) when a provider does not report usage, and for trimming context.
- Costs are estimates from configured prices.
- The API has no authentication; run it locally or behind your own gateway.
- Provider adapters are tested against simulated HTTP responses; run `scripts/smoke_test.py` with your own keys to confirm each provider you use.

## Tech stack

Python 3.11+, asyncio, Pydantic v2, OpenAI Python SDK, httpx, Streamlit, FastAPI, Uvicorn, pytest. No LangChain or LangGraph: the orchestration is plain async Python, written to be read.
