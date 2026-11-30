# Configuration reference

All choices in the app come from five JSON files in `config/`. Adding a model, domain or personality is a JSON edit; no code changes. Files are validated strictly when the app starts: unknown keys, missing fields, bad ranges and unknown prompt placeholders are all reported at once, as `file → location: message`.

Check your edits without starting the app:

```bash
python -m src.main check     # validate config/ and list missing API keys
python -m src.main list      # show enabled models, domains and personalities
```

In the Streamlit app, **Reload configuration** in the sidebar re-reads the files.

API keys never go in these files. Each model names an environment variable (`api_key_env`), and the value goes in `.env`.

---

## `models.json`

```json
{
  "schema_version": 1,
  "allow_duplicate_models": false,
  "providers": { "openai": { "type": "openai_compatible", "base_url": "https://api.openai.com/v1" } },
  "models": [ { "id": "gpt-4o-mini", "provider": "openai", "...": "..." } ]
}
```

`allow_duplicate_models`: if `false`, the three participants must use three different models.

### `providers.<name>`

| Field | Required | Meaning |
| --- | --- | --- |
| `type` | yes | `openai_compatible`, `gemini`, `ollama` or `mock` |
| `base_url` | for `openai_compatible` and `ollama` | API root, e.g. `https://openrouter.ai/api/v1`, `http://localhost:11434` |
| `timeout_seconds` | no | Per request (per chunk when streaming). Default: `reliability.request_timeout_seconds` |
| `max_retries` | no | Retries for transient errors. Default: `reliability.max_retries` |

`openai_compatible` covers OpenAI, OpenRouter, Groq, Together, Mistral, LM Studio, vLLM and anything else that speaks the OpenAI Chat Completions API.

### `models[]`

| Field | Required | Meaning |
| --- | --- | --- |
| `id` | yes | Your id for the model (lowercase, `a-z 0-9 _ . : -`) |
| `display_name` | yes | Shown in the UI |
| `provider` | yes | Key in `providers` |
| `provider_model_id` | yes | The model name the provider expects, e.g. `gpt-4o-mini`, `meta-llama/llama-3.1-70b-instruct` |
| `api_key_env` | for keyed providers | Environment variable holding the key, e.g. `OPENAI_API_KEY` |
| `enabled` | no (`true`) | `false` hides the model |
| `capabilities` | no | Any of `streaming`, `stream_usage` (usage reported at end of stream), `json_mode`, `system_prompt`, `temperature`. Missing capabilities are worked around (no streaming → one chunk; no system prompt → merged into the first user message; no temperature → not sent) |
| `output_token_param` | no (`max_tokens`) | `max_completion_tokens` for models that require the newer name |
| `limits.max_input_tokens` | yes | Default prompt budget per turn; older messages are dropped first when exceeded |
| `limits.max_output_tokens` | yes | Default reply length |
| `limits.context_window` | yes | Model's total context; `max_input_tokens + max_output_tokens` must fit |
| `limits.max_output_tokens_cap` | yes | Highest output limit the user may pick |
| `temperature.default/min/max` | yes | Default and allowed range (0 to 2) |
| `pricing.input_per_1m_usd`, `pricing.output_per_1m_usd` | no | Used for cost estimates. Without it the model's cost shows `n/a` |
| `avatar.emoji`, `avatar.color` | no | Chat bubble avatar and colour (`#RRGGBB`) |

### Add a model

1. If its provider is new, add an entry under `providers`.
2. Add an entry under `models` (copy an existing one and change `id`, `display_name`, `provider`, `provider_model_id`, `api_key_env`, limits, pricing).
3. Put the key in `.env`, then run `python -m src.main ping <id>`.

A local model with Ollama: `models.json` already contains `ollama-llama3.1-8b` (disabled). Install [Ollama](https://ollama.com), run `ollama pull llama3.1:8b`, set `"enabled": true` on that entry, and reload the configuration. No API key is needed; since it has no `pricing`, its cost shows `n/a`.

---

## `domains.json`

| Field | Meaning |
| --- | --- |
| `id`, `display_name`, `description` | Identity and sidebar text |
| `enabled` | `false` hides the domain |
| `is_custom` | `true` for the "Other / Custom" domain: the user types a name, instructions and criteria at debate time |
| `default_instructions` | Domain guidance added to every system prompt (required unless `is_custom`) |
| `evaluation_criteria` | Extra criteria the peer evaluators weigh, e.g. "Awareness of failure modes" |
| `prompt_templates[]` | `id`, `name`, `description`, `instructions`: the debate style, e.g. Architecture Review, Pros and Cons |

Shipped domains: General Discussion, AI and Machine Learning, Software Engineering, Data Science and Analytics, Telecom and Networking, Business and Strategy, Finance, Science and Technology, and Other / Custom.

---

## `personalities.json`

| Field | Meaning |
| --- | --- |
| `personalities[].id`, `name`, `short_label` | Identity; `short_label` (≤ 20 chars) is used in compact views |
| `personalities[].instructions` | How this debater behaves; added to the system prompt |
| `personalities[].behaviour.agreement_requires_justification` | If `true`, the text in `prompts.json` → `behaviour.agreement_requires_justification` is added to this personality's instructions (the model must say why it agrees) |
| `personalities[].enabled` | `false` hides it |
| `default_assignment` | Three personality ids, one per participant |

Shipped: Technical Analyst, Critical Challenger, Creative Innovator.

---

## `debate_settings.json`

| Field | Default | Meaning |
| --- | --- | --- |
| `room_name` | `AI Debate Room` | Header title |
| `participants.display_names` | Alpha, Beta, Gamma | Exactly three, unique |
| `rounds.default/min/max` | 3 / 1 / 10 | Debate rounds after the openings |
| `turn_limit.enabled` | `false` | Chat limit on or off by default |
| `turn_limit.max_turns_per_model` | 5 | Max times each model speaks in one debate |
| `turn_limit.min/max` | 2 / 30 | Range offered in the sidebar |
| `turn_limit.counts` | all four | Which turns count: `opening`, `rebuttal`, `final_position`, `follow_up` |
| `generation_overrides.temperature/max_output_tokens/max_input_tokens` | `null` | Debate-wide override of every model's default (`null` = use the model's own) |
| `phases.peer_evaluation`, `phases.final_consensus` | `true` | Run these after the debate |
| `phases.synthesis_participant` | 0 | Who writes the consensus report (0 = Alpha) |
| `reliability.request_timeout_seconds` | 60 | Default per-request timeout |
| `reliability.max_retries` | 2 | Default retries for transient errors |
| `reliability.retry_backoff_seconds` | 2.0 | First backoff delay; doubles each retry |
| `reliability.max_total_tokens_per_debate` | 200000 | Token budget for one debate (all calls) |
| `reliability.max_estimated_cost_usd_per_debate` | `null` | Optional estimated-cost limit |
| `streaming.enabled` | `true` | Stream replies by default |
| `evaluation.dimensions[]` | 7 | `id`, `label`, `description` of each scored dimension |
| `evaluation.score_min/score_max` | 1 / 10 | Score range |
| `evaluation.max_output_tokens`, `consensus_max_output_tokens` | 1500 / 2500 | Output limits for the report calls |
| `evaluation.temperature` | 0.2 | Low temperature for structured reports (clamped to each model's range) |
| `evaluation.json_repair_attempts` | 1 | How often an invalid JSON reply is sent back for repair |

### Settings precedence

For each participant: the value chosen in the sidebar (or API request) → `generation_overrides` → the model's default in `models.json`. Values outside the model's allowed range are clamped, and the clamp is logged.

### Chat limit

With a limit of N, each model speaks at most N times per debate. The opening and final position are reserved first, so a limit of 5 allows at most 3 rounds (1 + 3 + 1). If you ask for fewer rounds, the spare turns are available for follow-ups. Peer evaluation and the consensus report do not count toward the limit, but their tokens count toward the budget.

---

## `prompts.json`

| Field | Meaning |
| --- | --- |
| `system` | System prompt for every participant |
| `phases.opening/rebuttal/final_position/follow_up` | Instruction appended for each kind of turn |
| `transcript.participant_label`, `user_label`, `trimmed_notice` | How speakers and omitted messages are labelled in what models see |
| `behaviour.agreement_requires_justification` | Rule added for personalities with that behaviour switched on |
| `reports.peer_evaluation`, `consensus_system`, `consensus`, `json_repair` | Report prompts. `peer_evaluation`, `consensus` and `json_repair` must contain `{json_format}`; `consensus` must contain `{transcript}` |

Placeholders are written `{name}`; an unknown placeholder is a startup error.

| Where | Placeholders |
| --- | --- |
| `system` | `display_name`, `model_name`, `personality_name`, `personality_instructions`, `domain_name`, `domain_instructions`, `template_name`, `template_instructions`, `roster`, `max_output_tokens` |
| `phases.*` | all of the above plus `topic`, `round`, `total_rounds`, `turns_left` |
| `reports.peer_evaluation` | the `system` placeholders plus `topic`, `others`, `dimensions`, `criteria`, `score_min`, `score_max`, `json_format` |
| `reports.consensus_system` | `display_name`, `model_name`, `domain_name`, `roster` |
| `reports.consensus` | `topic`, `roster`, `criteria`, `transcript`, `json_format` |
| `reports.json_repair` | `error`, `json_format` |
| `transcript.participant_label` | `display_name`, `personality_name`, `model_name` |
| `transcript.trimmed_notice` | `count` |

Write a literal brace as `{{` or `}}`.

---

## Environment variables (`.env`)

| Variable | Meaning |
| --- | --- |
| `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `GEMINI_API_KEY` | Keys named by `api_key_env` in `models.json`; add your own names for new providers |
| `DEBATE_ROOM_DEMO` | `1` turns on demo mode for the API (the UI has a toggle) |
| `DEBATE_ROOM_LOG_LEVEL` | `DEBUG`, `INFO`, `WARNING`, `ERROR` |
| `DEBATE_ROOM_LOG_FILE` | Also log to this file (rotated at 2 MB, 3 kept) |
| `DEBATE_ROOM_LOG_FORMAT` | `text` or `json` |
