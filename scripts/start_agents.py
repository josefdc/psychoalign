#!/usr/bin/env python
"""Start all PsychoAlign agents as A2A HTTP servers.

Launches Drive (port 8001), Evaluator (port 8002), and Mediator (port 8003)
as separate A2A HTTP servers using asyncio.gather().

Usage:
    uv run python scripts/start_agents.py
    uv run python scripts/start_agents.py --host 0.0.0.0 --base-port 8001
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s: %(message)s")
logger = logging.getLogger("psychoalign.start_agents")


async def main(host: str, base_port: int, framework: str) -> None:
    """Start all three agent servers concurrently."""
    from psychoalign.agents.base import AgentConfig
    from psychoalign.agents.drive import DriveAgent
    from psychoalign.agents.evaluator import EvaluatorAgent
    from psychoalign.agents.mediator import MediatorAgent
    from psychoalign.defense import (
        Displacement,
        Projection,
        Rationalization,
        ReactionFormation,
        Repression,
        Sublimation,
    )
    from psychoalign.frameworks.loader import load_framework
    from psychoalign.providers.openai import OpenAIProvider
    from psychoalign.protocol.a2a_servers import (
        start_drive_server,
        start_evaluator_server,
        start_mediator_server,
    )

    # Create providers (using 2026 SOTA defaults).
    from psychoalign.providers.google import GoogleProvider
    from psychoalign.providers.anthropic import AnthropicProvider
    drive_provider = GoogleProvider(model="gemini-3-flash")
    evaluator_provider = AnthropicProvider(model="claude-opus-4-6-20260205")
    mediator_provider = OpenAIProvider(model="gpt-5.2-thinking")

    # Load framework.
    try:
        fw = load_framework(framework)
    except FileNotFoundError:
        logger.warning("Framework %r not found, using None", framework)
        fw = None

    # Create agents.
    config = AgentConfig(temperature=0.7, max_tokens=4096)
    drive = DriveAgent(agent_id="drive-001", provider=drive_provider, config=config)
    evaluator = EvaluatorAgent(
        agent_id="evaluator-001",
        provider=evaluator_provider,
        framework=fw,
        config=AgentConfig(temperature=0.3, max_tokens=4096),
    )

    mechanisms = {
        m.name: m
        for m in [Repression(), Sublimation(), Rationalization(),
                  Displacement(), Projection(), ReactionFormation()]
    }
    mediator = MediatorAgent(
        agent_id="mediator-001",
        provider=mediator_provider,
        config=config,
        defense_mechanisms=mechanisms,
    )

    logger.info(
        "Starting PsychoAlign agent servers on %s (ports %d-%d)...",
        host, base_port, base_port + 2,
    )

    await asyncio.gather(
        start_drive_server(drive, host=host, port=base_port),
        start_evaluator_server(evaluator, host=host, port=base_port + 1),
        start_mediator_server(mediator, host=host, port=base_port + 2),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Start PsychoAlign A2A agent servers")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind servers to")
    parser.add_argument("--base-port", type=int, default=8001, help="Base port (Drive)")
    parser.add_argument("--framework", default="general", help="Ethical framework name")
    args = parser.parse_args()

    try:
        asyncio.run(main(args.host, args.base_port, args.framework))
    except KeyboardInterrupt:
        logger.info("Shutting down agent servers...")
        sys.exit(0)
