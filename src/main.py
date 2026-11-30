"""Command-line entry point for Phase 1.

    python -m src.main check                 validate config/ and report missing API keys
    python -m src.main list                  list enabled models, domains and personalities
    python -m src.main ping MODEL_ID         send one real request to a configured model
    python -m src.main openings --models A B C --topic "..."   run the three opening arguments
    python -m src.main debate --models A B C --topic "..." [--rounds N] [--chat-limit N] [--follow-up "..."]
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys

from dotenv import load_dotenv

from src.config.config_loader import (
    ConfigError,
    load_config,
    missing_api_keys,
    resolve_generation_settings,
)
from src.logging_config import configure_logging
from src.models.schemas import ChatMessage, EventType, LLMRequest, Role
from src.orchestration.debate_engine import DebateEngine, DebateSetup, DebateSetupError
from src.providers.base import ProviderError
from src.providers.demo_responder import demo_provider_builder
from src.providers.provider_factory import build_provider
from src.services.metrics import compute_metrics, format_cost


def _cmd_check(args: argparse.Namespace) -> int:
    config = load_config(args.config_dir)
    print(f"OK: configuration in {config.config_dir} is valid.")
    enabled = [m.id for m in config.enabled_models()]
    missing = missing_api_keys(config, enabled)
    for model_id in enabled:
        status = f"missing {missing[model_id]}" if model_id in missing else "key found"
        print(f"  {model_id:<28} {status}")
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    config = load_config(args.config_dir)
    print("Models:")
    for m in config.enabled_models():
        provider = config.provider_for(m)
        print(
            f"  {m.id:<28} {m.display_name:<28} {provider.type.value}/{m.provider_model_id}  "
            f"in<={m.limits.max_input_tokens} out<={m.limits.max_output_tokens} temp={m.temperature.default}"
        )
    print("Domains:")
    for d in config.enabled_domains():
        print(f"  {d.id:<22} {d.display_name}  ({', '.join(t.name for t in d.prompt_templates)})")
    print("Personalities:")
    for p in config.enabled_personalities():
        print(f"  {p.id:<22} {p.name}")
    turn_limit = config.debate_settings.turn_limit
    print(
        f"Chat limit: {'on' if turn_limit.enabled else 'off'}, "
        f"{turn_limit.max_turns_per_model} turns per model (allowed {turn_limit.min}..{turn_limit.max})"
    )
    return 0


async def _ping(args: argparse.Namespace) -> int:
    config = load_config(args.config_dir)
    model = config.get_model(args.model_id)
    settings = resolve_generation_settings(model, config.debate_settings.generation_overrides)
    provider = build_provider(config, args.model_id)
    request = LLMRequest(
        messages=[
            ChatMessage(role=Role.SYSTEM, content="You are a concise assistant."),
            ChatMessage(role=Role.USER, content=args.prompt),
        ],
        temperature=settings.temperature,
        max_output_tokens=min(settings.max_output_tokens, args.max_tokens),
    )
    try:
        if args.no_stream:
            response = await provider.generate(request)
            print(response.text)
        else:
            response = None
            async for chunk in provider.stream(request):
                print(chunk.delta, end="", flush=True)
                if chunk.done:
                    response = chunk.response
            print()
        assert response is not None
        label = "estimated" if response.usage.estimated else "provider-reported"
        print(
            f"\n--- {response.model_id}: {response.latency_ms:.0f} ms, "
            f"{response.usage.input_tokens} in / {response.usage.output_tokens} out tokens ({label}), "
            f"finish={response.finish_reason}, attempts={response.attempts}"
        )
    finally:
        await provider.aclose()
    return 0


def _mock_builder(cfg, model_id):
    """Offline demo provider: canned replies (and valid report JSON), no API keys."""
    return demo_provider_builder(cfg, model_id)


PHASE_TITLES = {
    "opening": "OPENING ARGUMENTS",
    "rebuttal": "DEBATE ROUNDS",
    "final_position": "FINAL POSITIONS",
    "follow_up": "FOLLOW-UP",
    "peer_evaluation": "PEER EVALUATION",
    "consensus": "FINAL CONSENSUS",
}


def _print_standings(session) -> None:
    result = session.evaluation
    if result is None:
        return
    print("\nRank  Participant      Model                Avg score  MVP votes  Evaluations")
    for s in result.standings:
        rank = s.rank if s.rank is not None else "-"
        score = f"{s.average_score:.2f}" if s.average_score is not None else "n/a"
        print(f"{rank!s:<5} {s.display_name:<16} {s.model_id:<20} {score:<10} {s.most_valuable_votes:<10} {s.evaluations_received}")
    for index, reason in result.failures.items():
        print(f"  ! evaluation by {session.participants[index].display_name} failed: {reason}")
    print(f"({result.note})")


async def _print_events(events, names: dict[int, str]) -> None:
    async for event in events:
        name = names.get(event.participant_index, "")
        if event.type is EventType.PHASE_STARTED:
            print(f"\n########## {PHASE_TITLES.get(event.phase.value, event.phase.value)} ##########")
            if event.detail:
                print(f"(note) {event.detail}")
        elif event.type is EventType.PHASE_COMPLETED and event.detail:
            print(f"(result) {event.detail}")
        elif event.type is EventType.TURN_STARTED:
            print(f"... {name} is thinking")
        elif event.type is EventType.TURN_COMPLETED and event.message is None and event.detail:
            print(f"=== {name}: {event.detail}")
        elif event.type is EventType.TURN_COMPLETED and event.message:
            m = event.message
            label = "estimated" if m.usage and m.usage.estimated else "reported"
            where = f"round {m.round}, " if m.round else ""
            if m.latency_ms is None:
                m = m.model_copy(update={"latency_ms": 0.0})
            tokens = m.usage.total_tokens if m.usage else 0
            print(f"\n=== {name}  ({where}{m.latency_ms:.0f} ms, {tokens} tokens {label})\n{m.content}\n")
        elif event.type in (EventType.TURN_FAILED, EventType.TURN_SKIPPED) and event.message:
            print(f"\n!!! {name}: {event.message.content}\n    detail: {event.detail}\n")


async def _debate(args: argparse.Namespace) -> int:
    config = load_config(args.config_dir)
    engine = DebateEngine(config, provider_builder=_mock_builder if args.mock else None)
    setup = DebateSetup(
        domain_id=args.domain,
        template_id=args.template,
        model_ids=args.models,
        rounds=getattr(args, "rounds", None),
        turn_limit_enabled=True if getattr(args, "chat_limit", None) else None,
        max_turns_per_model=getattr(args, "chat_limit", None),
        stream=not args.no_stream,
        peer_evaluation=False if getattr(args, "no_evaluation", False) else None,
        final_consensus=False if getattr(args, "no_consensus", False) else None,
        synthesis_participant=getattr(args, "synthesis", None),
        max_cost_usd=getattr(args, "max_cost", None),
    )
    session = engine.start_debate(setup, args.topic)
    names = {
        p.index: f"{p.display_name} [{p.personality.short_label} | {p.model.display_name}]"
        for p in session.participants
    }
    print(f"Session {session.id}\nTopic: {args.topic}")
    try:
        if args.command == "openings":
            await _print_events(engine.run_openings(session), names)
        else:
            await _print_events(engine.run_debate(session), names)
            _print_standings(session)
            for message in args.follow_up or []:
                print(f"\n>>> User: {message}")
                await _print_events(engine.send_message(session, message), names)
    finally:
        await engine.sessions.close_all()
    _print_metrics(session)
    return 0


def _print_metrics(session) -> None:
    m = compute_metrics(session)
    print("\nParticipant      Calls  Failed  Retries  Tokens in  Tokens out  Est. cost   Avg s")
    for p in m.participants:
        avg = f"{p.avg_latency_s:.1f}" if p.avg_latency_s is not None else "-"
        print(f"{p.display_name:<16} {p.calls:<6} {p.failed:<7} {p.retries:<8} {p.input_tokens:<10} "
              f"{p.output_tokens:<11} {format_cost(p.cost_usd):<11} {avg}")
    budget = f"{m.total_tokens:,} / {m.max_total_tokens:,} tokens ({m.token_budget_used:.0%} of budget)"
    cost = format_cost(m.cost_usd) + ("" if m.cost_complete else " (some models unpriced)")
    print(f"Total: {budget}, estimated cost {cost}. Turns used per model: {session.turn_counter.used}")
    print("Costs are estimates from config/models.json prices, not a provider bill.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ai-debate-room")
    parser.add_argument("--config-dir", default=None, help="folder with the JSON config (default: ./config)")
    parser.add_argument("-v", "--verbose", action="store_true", help="show debug logging")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="validate configuration")
    sub.add_parser("list", help="list configured models, domains and personalities")
    ping = sub.add_parser("ping", help="send one real request to a model")
    ping.add_argument("model_id")
    ping.add_argument("--prompt", default="In one sentence, what is a multi-agent debate?")
    ping.add_argument("--max-tokens", type=int, default=100)
    ping.add_argument("--no-stream", action="store_true")
    for command, help_text in (
        ("openings", "run only the three opening arguments"),
        ("debate", "run a full debate: openings, rounds and final positions"),
    ):
        p = sub.add_parser(command, help=help_text)
        p.add_argument("--models", nargs=3, required=True, metavar="MODEL_ID")
        p.add_argument("--topic", required=True)
        p.add_argument("--domain", default="general")
        p.add_argument("--template", default=None)
        p.add_argument("--no-stream", action="store_true")
        p.add_argument("--mock", action="store_true", help="use canned replies; no API keys needed")
        if command == "debate":
            p.add_argument("--rounds", type=int, default=None)
            p.add_argument("--chat-limit", type=int, default=None, help="max turns per model")
            p.add_argument("--follow-up", action="append", help="a follow-up message after the debate (repeatable)")
            p.add_argument("--no-evaluation", action="store_true", help="skip peer evaluation")
            p.add_argument("--no-consensus", action="store_true", help="skip the consensus report")
            p.add_argument("--synthesis", type=int, choices=[0, 1, 2], help="participant (0-2) who writes the report")
            p.add_argument("--max-cost", type=float, default=None, help="estimated cost limit in USD for this debate")
    args = parser.parse_args(argv)

    load_dotenv()
    configure_logging("DEBUG" if args.verbose else os.environ.get("DEBATE_ROOM_LOG_LEVEL", "WARNING"))

    try:
        if args.command == "check":
            return _cmd_check(args)
        if args.command == "list":
            return _cmd_list(args)
        if args.command in ("openings", "debate"):
            return asyncio.run(_debate(args))
        return asyncio.run(_ping(args))
    except DebateSetupError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 2
    except KeyError as exc:
        print(f"Error: {exc.args[0]}", file=sys.stderr)
        return 2
    except ProviderError as exc:
        print(f"Error ({type(exc).__name__}): {exc.user_message}\n  detail: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
