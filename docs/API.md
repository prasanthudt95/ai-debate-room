# HTTP API

The API wraps the same engine as the Streamlit app.

```bash
uvicorn src.api.server:app --reload             # real providers, keys from .env
DEBATE_ROOM_DEMO=1 uvicorn src.api.server:app   # demo mode: canned replies, no keys, no network
```

Interactive documentation (OpenAPI): http://localhost:8000/docs

Debates are kept in memory for as long as the server runs. There is no authentication: run it locally or put it behind your own gateway.

## Endpoints

| Method | Path | Body | Response |
| --- | --- | --- | --- |
| GET | `/health` | | `{"status": "ok", "demo_mode": bool, "sessions": int}` |
| GET | `/config` | | Enabled models (with `api_key`: `found` / `missing` / `not needed`), domains and templates, personalities, defaults |
| POST | `/debates` | Debate setup + `topic` | `201` with the new debate (status `created`) |
| GET | `/debates` | | Summaries: id, topic, domain, status, created_at, message count |
| GET | `/debates/{id}` | | Full state: participants and their settings, transcript, failed turns, evaluation, consensus, tokens, estimated cost |
| GET | `/debates/{id}/metrics` | | Totals, per-participant and per-phase metrics |
| GET | `/metrics` | | Totals across all debates, by model |
| POST | `/debates/{id}/run` | | **Stream**: openings, rounds, final positions, peer evaluation, consensus |
| POST | `/debates/{id}/messages` | `{"text": "..."}` | **Stream**: follow-up answered by all three models |
| POST | `/debates/{id}/retry/{participant}` | | **Stream**: retry that participant's failed turn |
| POST | `/debates/{id}/evaluation` | | **Stream**: run peer evaluation (if it was switched off) |
| POST | `/debates/{id}/evaluation/retry/{participant}` | | **Stream**: retry a failed evaluation |
| POST | `/debates/{id}/consensus` | | **Stream**: run or re-run the consensus report |
| DELETE | `/debates/{id}` | | `204`; closes the debate's provider connections |

Participants are numbered 0, 1, 2 (Alpha, Beta, Gamma).

### Create a debate

Only `domain_id`, `model_ids` and `topic` are required; everything else falls back to `config/debate_settings.json`.

```json
{
  "topic": "Should organizations replace traditional network monitoring with AI-driven monitoring?",
  "domain_id": "telecom_networking",
  "template_id": "architecture_review",
  "model_ids": ["gpt-4o-mini", "gpt-4o", "gemini-2.5-flash"],
  "personality_ids": ["technical_analyst", "critical_challenger", "creative_innovator"],
  "participant_overrides": [
    {"temperature": 0.3, "max_output_tokens": 600, "max_input_tokens": 8000},
    {},
    {"temperature": 1.0}
  ],
  "rounds": 2,
  "turn_limit_enabled": true,
  "max_turns_per_model": 5,
  "stream": true,
  "peer_evaluation": true,
  "final_consensus": true,
  "synthesis_participant": 0,
  "max_cost_usd": 0.50,
  "demo": false
}
```

For the custom domain use `"domain_id": "custom"` and add `"custom_domain": {"name": "...", "instructions": "...", "evaluation_criteria": ["..."]}`.

### Errors

| Status | When |
| --- | --- |
| `400` | A selected model's API key is not set (the message names the variable) |
| `404` | Unknown debate id |
| `409` | The step cannot run now, e.g. running a debate twice, retrying when nothing failed, sending a message while a step is running |
| `422` | Invalid setup (unknown model, same model twice, rounds out of range, unknown field...) |

Errors look like `{"detail": "each participant must use a different model (allow_duplicate_models is false)"}`.

## Streams

Streaming endpoints return `text/event-stream` (Server-Sent Events):

```
event: turn_started
data: {"type": "turn_started", "session_id": "…", "phase": "opening", "participant_index": 1, "delta": "", "message": null, "detail": null}

event: token
data: {"type": "token", "phase": "opening", "participant_index": 1, "delta": "Traditional monitoring …", …}

event: turn_completed
data: {"type": "turn_completed", "phase": "opening", "participant_index": 1, "message": {"id": "…", "content": "…", "usage": {"input_tokens": 412, "output_tokens": 230, "total_tokens": 642, "estimated": false}, "latency_ms": 3810.4, "truncated": false, …}, …}

event: done
data: {}
```

| Event | Meaning |
| --- | --- |
| `phase_started` | A phase begins (`opening`, `rebuttal`, `final_position`, `follow_up`, `peer_evaluation`, `consensus`). `detail` may carry a note, e.g. that the chat limit reduced the rounds |
| `turn_started` | A model starts thinking |
| `token` | Streamed text in `delta` |
| `turn_completed` | A reply is done; `message` is the transcript entry (for evaluations, `detail` summarises the scores) |
| `turn_failed` | A model failed; `message.content` is the user-facing reason, `message.error_type` the error class |
| `turn_skipped` | Not run because of the chat limit or a budget; `detail` says which |
| `phase_completed` | A phase ended; for peer evaluation `detail` names the winner |
| `error` | An unexpected server error ended the stream |
| `done` | The stream finished normally |

Closing the connection stops the step, like the Stop button in the UI; the debate is then marked `stopped`.

## Examples

curl:

```bash
ID=$(curl -s -X POST localhost:8000/debates -H 'content-type: application/json' \
  -d '{"domain_id":"general","model_ids":["gpt-4o-mini","gpt-4o","gemini-2.5-flash"],"rounds":1,"topic":"Is remote work better?"}' \
  | jq -r .id)
curl -N -X POST localhost:8000/debates/$ID/run
curl -N -X POST localhost:8000/debates/$ID/messages -H 'content-type: application/json' -d '{"text":"What about cost?"}'
curl -s localhost:8000/debates/$ID/metrics | jq .totals
```

Python (httpx):

```python
import json
import httpx

with httpx.Client(base_url="http://localhost:8000", timeout=None) as client:
    debate = client.post("/debates", json={
        "domain_id": "general",
        "model_ids": ["gpt-4o-mini", "gpt-4o", "gemini-2.5-flash"],
        "rounds": 1,
        "topic": "Is remote work better?",
    }).json()

    with client.stream("POST", f"/debates/{debate['id']}/run") as response:
        event = None
        for line in response.iter_lines():
            if line.startswith("event: "):
                event = line[7:]
            elif line.startswith("data: ") and event == "turn_completed":
                data = json.loads(line[6:])
                if data["message"]:
                    print(data["message"]["display_name"], "→", data["message"]["content"][:80])

    print(client.get(f"/debates/{debate['id']}").json()["evaluation"]["standings"][0]["display_name"])
```
