"""Pydantic schemas for every structured LLM output and cross-agent payload.

No agent parses free-form JSON: LLM data extraction goes through
`ChatOpenAI.with_structured_output(<schema>)`, and both retrieval backends
(HDQA, Research) hand evidence downstream in the same `Evidence` shape so the
Revisor never needs source-specific handling.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class Evidence(BaseModel):
    """Uniform evidence unit shared by HDQA and the Research Agent."""

    claim: str = Field(description="The statement or paper title this evidence supports")
    source: str = Field(description="KG triple text, web URL, or OpenAlex node id")
    snippet: str = Field(default="", description="Supporting text excerpt")
    origin: Literal["kg", "web", "openalex"] = "kg"


class ProfileTurn(BaseModel):
    """Dialog Agent's next profile-building question."""

    question: str = Field(description="The next question to ask the user to build their research profile")
    profile_complete: bool = Field(
        description="True once enough is known (interests, preferred methods, dislikes, constraints) to recommend"
    )


class DialogAssessment(BaseModel):
    """Dialog Agent's semantic read of the user's LATEST answer against memory.

    Contradiction is detected here by LLM judgment (NOT predefined keywords);
    the Memory Agent then executes the retirement.
    """

    contradiction: bool = Field(
        description="True if the latest answer reverses/contradicts an existing profile entry"
    )
    contradicted_entry_ids: list[int] = Field(
        default_factory=list,
        description="entry_ids from the profile that the latest answer contradicts and should be retired",
    )
    needs_clarification: bool = Field(
        default=False,
        description="True if the latest answer is ambiguous (unresolved 'it'/'that one'/vague reference)",
    )
    clarifying_question: Optional[str] = Field(
        default=None, description="If ambiguous, the disambiguation question to ask next"
    )
    note: str = Field(default="", description="Brief reasoning for the assessment")


class MemoryOp(BaseModel):
    cylinder_type: Literal["preference", "dispreference"]
    layer: Literal["abstract", "intermediate", "concrete"]
    op: Literal["write", "add", "merge", "update"] = "write"
    content: str = Field(description="Short factual preference observation")


class MemoryOps(BaseModel):
    ops: list[MemoryOp] = Field(default_factory=list)


class StalenessVerdict(BaseModel):
    """Which currently-active memory entries are outdated given the profile."""

    retire_ids: list[int] = Field(
        default_factory=list,
        description="entry_ids of entries that contradict or are superseded by the current profile",
    )
    reason: str = Field(default="", description="Brief justification")


class KGQueryPlan(BaseModel):
    """Orchestrator's fan-out: distinct KG queries derived from the profile."""

    queries: list[str] = Field(
        description="Distinct, self-contained scholarly search queries covering the profile's facets"
    )


class IngestedPaper(BaseModel):
    """One web result normalized into a KG-ingestible paper (or rejected)."""

    index: int = Field(description="0-based index of the web result this refers to")
    valid: bool = Field(
        description="True only if this is a real, relevant scholarly paper worth adding to the KG"
    )
    title: str = Field(description="Clean paper/work title")
    abstract: str = Field(description="A clean 1-3 sentence abstract/summary of the work")
    concepts: list[str] = Field(default_factory=list, description="Key topical concepts")
    publication_year: Optional[int] = Field(default=None)


class IngestionPlan(BaseModel):
    papers: list[IngestedPaper] = Field(default_factory=list)


class RevisorVerdict(BaseModel):
    """Rubric scores + a refine proposal. The hub derives the final route."""

    faithfulness: int = Field(ge=1, le=5, description="Every claim traceable to provided evidence")
    relevance: int = Field(ge=1, le=5, description="Answer matches the profile's information need")
    coverage: int = Field(ge=1, le=5, description="Evidence spans the profile's facets/constraints")
    refine_target: Literal["none", "hdqa", "research"] = Field(
        description="none = good enough; hdqa = re-query the KG; research = go to open web"
    )
    refined_query: Optional[str] = Field(
        default=None, description="A sharper query for the chosen refine_target"
    )
    comment: str = Field(description="Helpful comment to the orchestrator explaining the proposal")
