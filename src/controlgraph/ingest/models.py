"""Data contracts for ingestion: parsed manuals, chunks and extracted knowledge."""
from __future__ import annotations

from pydantic import BaseModel, Field


class Line(BaseModel):
    page: int
    text: str


class Manual(BaseModel):
    id: str                 # e.g. "xd200"
    title: str
    family: str             # equipment family, e.g. "XD-200"
    source: str             # file path
    lines: list[Line] = Field(default_factory=list)


class Chunk(BaseModel):
    id: str
    manual_id: str
    family: str
    section: str            # breadcrumb, e.g. "6 Fault List > F0001 Overcurrent"
    kind: str               # fault | procedure | section
    page_start: int
    page_end: int
    text: str               # body text, prefixed with a context header

    def citation(self) -> str:
        pages = f"p.{self.page_start}" if self.page_start == self.page_end else f"pp.{self.page_start}-{self.page_end}"
        return f"[{self.id} | {self.family} {pages}]"


# ---------- extraction schema (also used as the LLM JSON schema) ----------

class ExtractedCause(BaseModel):
    text: str = Field(description="The cause, copied verbatim from the manual")
    actions: list[str] = Field(default_factory=list, description="Corrective actions for this cause, verbatim")


class ExtractedFault(BaseModel):
    code: str = Field(description="Fault code exactly as printed, e.g. F0001")
    name: str
    severity: str | None = None
    description: str | None = None
    causes: list[ExtractedCause] = Field(default_factory=list)


class ExtractedProcedure(BaseModel):
    proc_id: str = Field(description="Procedure identifier, e.g. PR-03")
    title: str
    steps: list[str] = Field(default_factory=list)


class ExtractedParameter(BaseModel):
    param_id: str = Field(description="Parameter number, e.g. P2.03")
    name: str
    description: str | None = None


class ChunkExtraction(BaseModel):
    faults: list[ExtractedFault] = Field(default_factory=list)
    procedures: list[ExtractedProcedure] = Field(default_factory=list)
    parameters: list[ExtractedParameter] = Field(default_factory=list)
