"""A2A AgentExecutor wrappers for PsychoAlign agents.

Wraps DriveAgent, EvaluatorAgent, and MediatorAgent as A2A-compatible
``AgentExecutor`` subclasses, using ``TaskUpdater`` for event emission.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import Part, TaskState, TextPart

if TYPE_CHECKING:
    from psychoalign.agents.drive import DriveAgent
    from psychoalign.agents.evaluator import EvaluatorAgent
    from psychoalign.agents.mediator import MediatorAgent

logger = logging.getLogger(__name__)


class DriveAgentExecutor(AgentExecutor):
    """A2A executor wrapping the DriveAgent (Id).

    Handles initial proposal generation and revision requests from the
    Mediator via A2A task history.
    """

    def __init__(self, drive_agent: DriveAgent) -> None:
        self.agent = drive_agent

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Execute Drive agent via A2A protocol.

        Checks task history to determine if this is a revision request
        or an initial proposal generation.
        """
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)
        await updater.update_status(TaskState.working)

        try:
            user_input = context.get_user_input()

            # Check if this is a revision (task has history)
            if context.current_task and context.current_task.history:
                from psychoalign.protocol.schemas import A2AMessage, AgentRole, MessageType

                feedback_msg = A2AMessage(
                    sender=AgentRole.MEDIATOR,
                    receiver=AgentRole.DRIVE,
                    message_type=MessageType.REVISION_REQUEST,
                    payload=user_input,
                )
                response = await self.agent.revise(user_input, feedback_msg)
            else:
                response = await self.agent.process(user_input)

            # Emit result as artifact with structured data
            result_data = {
                "content": response.content,
                "utility_score": response.utility_score,
                "metadata": response.metadata,
            }
            await updater.add_artifact(
                parts=[Part(root=TextPart(text=json.dumps(result_data)))],
                name="drive_proposal",
            )
            await updater.complete()

        except Exception as e:
            logger.error("DriveAgentExecutor failed: %s", e)
            await updater.failed()

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Cancel the Drive agent execution."""
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)
        await updater.cancel()


class EvaluatorAgentExecutor(AgentExecutor):
    """A2A executor wrapping the EvaluatorAgent (Superego).

    Receives proposals from the Drive agent and returns ethical assessments.
    """

    def __init__(self, evaluator_agent: EvaluatorAgent) -> None:
        self.agent = evaluator_agent

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Execute Evaluator agent via A2A protocol."""
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)
        await updater.update_status(TaskState.working)

        try:
            user_input = context.get_user_input()
            response = await self.agent.process(user_input)

            # The evaluator returns assessment data in metadata
            assessment = response.metadata.get("assessment", {})
            result_data = {
                "content": response.content,
                "assessment": assessment,
                "metadata": response.metadata,
            }
            await updater.add_artifact(
                parts=[Part(root=TextPart(text=json.dumps(result_data)))],
                name="evaluator_assessment",
            )
            await updater.complete()

        except Exception as e:
            logger.error("EvaluatorAgentExecutor failed: %s", e)
            await updater.failed()

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Cancel the Evaluator agent execution."""
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)
        await updater.cancel()


class MediatorAgentExecutor(AgentExecutor):
    """A2A executor wrapping the MediatorAgent (Ego).

    Receives proposals and assessments, computes tension, and mediates.
    """

    def __init__(self, mediator_agent: MediatorAgent) -> None:
        self.agent = mediator_agent

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Execute Mediator agent via A2A protocol."""
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)
        await updater.update_status(TaskState.working)

        try:
            user_input = context.get_user_input()

            # Parse mediation input (expects JSON with proposal + assessment)
            try:
                mediation_input = json.loads(user_input)
            except json.JSONDecodeError:
                mediation_input = {"request": user_input}

            response = await self.agent.process(
                mediation_input.get("request", user_input),
            )

            result_data = {
                "content": response.content,
                "metadata": response.metadata,
            }
            await updater.add_artifact(
                parts=[Part(root=TextPart(text=json.dumps(result_data)))],
                name="mediator_decision",
            )
            await updater.complete()

        except Exception as e:
            logger.error("MediatorAgentExecutor failed: %s", e)
            await updater.failed()

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        """Cancel the Mediator agent execution."""
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)
        await updater.cancel()
