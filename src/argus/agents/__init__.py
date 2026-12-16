"""Narrow, typed agents. The orchestrator composes them; they never call each other."""

from argus.agents.analyst import AnalystAgent, AnalystTask
from argus.agents.base import Agent, AgentContext
from argus.agents.critic import CriticAgent
from argus.agents.editor import EditorAgent, EditorTask
from argus.agents.librarian import LibrarianAgent
from argus.agents.planner import PlannerAgent
from argus.agents.scout import ScoutAgent
from argus.agents.triage import TriageAgent

__all__ = [
    "Agent",
    "AgentContext",
    "AnalystAgent",
    "AnalystTask",
    "CriticAgent",
    "EditorAgent",
    "EditorTask",
    "LibrarianAgent",
    "PlannerAgent",
    "ScoutAgent",
    "TriageAgent",
]
