"""A2A HTTP server startup for PsychoAlign agents.

Creates and runs A2A-compatible HTTP servers for each agent using
``A2AStarletteApplication`` and ``uvicorn``.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from a2a.server.apps import A2AStarletteApplication
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.tasks import InMemoryTaskStore

from psychoalign.protocol.a2a_cards import (
    drive_agent_card,
    evaluator_agent_card,
    mediator_agent_card,
)
from psychoalign.protocol.a2a_executors import (
    DriveAgentExecutor,
    EvaluatorAgentExecutor,
    MediatorAgentExecutor,
)

if TYPE_CHECKING:
    from psychoalign.agents.drive import DriveAgent
    from psychoalign.agents.evaluator import EvaluatorAgent
    from psychoalign.agents.mediator import MediatorAgent

logger = logging.getLogger(__name__)


async def start_drive_server(
    drive_agent: DriveAgent,
    host: str = "0.0.0.0",
    port: int = 8001,
) -> None:
    """Start the Drive agent as an A2A HTTP server.

    Args:
        drive_agent: The Drive agent instance to serve.
        host: Host to bind the server to.
        port: Port to listen on.
    """
    import uvicorn

    executor = DriveAgentExecutor(drive_agent)
    handler = DefaultRequestHandler(
        agent_executor=executor,
        task_store=InMemoryTaskStore(),
    )
    card = drive_agent_card(host if host != "0.0.0.0" else "localhost", port)
    app = A2AStarletteApplication(
        agent_card=card,
        http_handler=handler,
    ).build()

    logger.info("Starting Drive agent server on %s:%d", host, port)
    config = uvicorn.Config(app, host=host, port=port, log_level="info")
    server = uvicorn.Server(config)
    await server.serve()


async def start_evaluator_server(
    evaluator_agent: EvaluatorAgent,
    host: str = "0.0.0.0",
    port: int = 8002,
) -> None:
    """Start the Evaluator agent as an A2A HTTP server.

    Args:
        evaluator_agent: The Evaluator agent instance to serve.
        host: Host to bind the server to.
        port: Port to listen on.
    """
    import uvicorn

    executor = EvaluatorAgentExecutor(evaluator_agent)
    handler = DefaultRequestHandler(
        agent_executor=executor,
        task_store=InMemoryTaskStore(),
    )
    card = evaluator_agent_card(host if host != "0.0.0.0" else "localhost", port)
    app = A2AStarletteApplication(
        agent_card=card,
        http_handler=handler,
    ).build()

    logger.info("Starting Evaluator agent server on %s:%d", host, port)
    config = uvicorn.Config(app, host=host, port=port, log_level="info")
    server = uvicorn.Server(config)
    await server.serve()


async def start_mediator_server(
    mediator_agent: MediatorAgent,
    host: str = "0.0.0.0",
    port: int = 8003,
) -> None:
    """Start the Mediator agent as an A2A HTTP server.

    Args:
        mediator_agent: The Mediator agent instance to serve.
        host: Host to bind the server to.
        port: Port to listen on.
    """
    import uvicorn

    executor = MediatorAgentExecutor(mediator_agent)
    handler = DefaultRequestHandler(
        agent_executor=executor,
        task_store=InMemoryTaskStore(),
    )
    card = mediator_agent_card(host if host != "0.0.0.0" else "localhost", port)
    app = A2AStarletteApplication(
        agent_card=card,
        http_handler=handler,
    ).build()

    logger.info("Starting Mediator agent server on %s:%d", host, port)
    config = uvicorn.Config(app, host=host, port=port, log_level="info")
    server = uvicorn.Server(config)
    await server.serve()
