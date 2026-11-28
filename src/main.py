"""Command-line entry point for Phase 1.

    python -m src.main check                 validate config/ and report missing API keys
    python -m src.main list                  list enabled models, domains and personalities
    python -m src.main ping MODEL_ID         send one real request to a configured model
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys

from dotenv import load_dotenv

from src.config.config_loader import ConfigError, load_config, missing_api_keys, resolve_generation_settings
from src.models.schemas import ChatMessage, LLMRequest, Role
from src.providers.base import ProviderError
from src.providers.provider_factory import build_provider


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
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    load_dotenv()

    try:
        if args.command == "check":
            return _cmd_check(args)
        if args.command == "list":
            return _cmd_list(args)
        return asyncio.run(_ping(args))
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
