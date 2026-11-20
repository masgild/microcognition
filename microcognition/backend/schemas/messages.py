from enum import Enum
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.components.chat_knowledge import background_followup

Mode = Literal["chat", "email", "analyze", "dataset"]


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    max_iterations: int = Field(4, ge=1, le=12)
    max_interpretations: int = Field(2, ge=1, le=4)
    max_evaluations: int = Field(2, ge=0, le=6)
    max_generations: int = Field(2, ge=1, le=4)
    max_processing_seconds: float = Field(120, ge=1, le=300)
    orchestrator_temperature: float = Field(0.1, ge=0, le=2)
    orchestrator_max_tokens: int = Field(96, ge=8, le=256)
    generator_temperature: float | None = Field(None, ge=0, le=2)
    generator_max_tokens: int | None = Field(None, ge=16, le=1536)
    cpu_threads: int = Field(8, ge=1, le=16)


class FormOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    length: Literal["Short", "Medium", "Detailed"]

    @property
    def word_limit(self):
        return {"Short": 59, "Medium": 100, "Detailed": 200}[self.length]


class EmailForm(FormOptions):
    mode: Literal["email"]
    tone: Literal["Formal", "Warm", "Direct", "Persuasive"]

    def instruction(self):
        return (
            f"Write a {self.tone.lower()} outgoing email. Use only the supplied facts. "
            "Start with Subject:, then a greeting, the sender's message and signature. "
            "Use the supplied subject, recipient and sender when provided. "
            "Keep the body to one or two sentences for a short email. "
            f"Maximum {self.word_limit} words in total. Do not invent names, locations, dates, or times."
        )


class AnalysisForm(FormOptions):
    mode: Literal["analyze"]
    kind: Literal["Summary", "Key takeaways", "Action items"]

    def instruction(self):
        task = {
            "Summary": "Summarize the document concisely. Preserve its decisions, names and deadlines.",
            "Key takeaways": "List the main findings as bullet points. Preserve names, dates and negation.",
            "Action items": "List only agreed tasks as bullets. For each, copy the owner, task and deadline from the document. Exclude declined proposals. If none are stated, say 'No action items stated.'",
        }[self.kind]
        return f"{task} Use only the supplied source. Maximum {self.word_limit} words."


class DatasetForm(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["dataset"]
    step: Literal["suggest", "sample", "generate", "validate"]
    format: Literal["JSONL", "JSON", "CSV"] = "JSONL"

    def instruction(self):
        if self.step == "suggest":
            return (
                "Analyze the supplied PDF excerpt and suggest 3 distinct, practical dataset types "
                "that can be created from it. For each suggestion, provide: Title, Fields/Schema, and Prompt. "
                "Keep suggestions grounded in what actually appears in the text."
            )
        if self.step == "sample":
            fmt_hint = {
                "JSONL": "Output 2-3 valid JSON objects, one per line (JSONL), with no markdown code fences or prose.",
                "JSON": "Output a valid JSON array of 2-3 objects with no markdown code fences or prose.",
                "CSV": "Output valid CSV with a header row and 2-3 data rows, with no markdown code fences or prose.",
            }[self.format]
            return (
                f"Generate a small sample dataset in {self.format} format strictly grounded in the supplied PDF text. "
                f"{fmt_hint} Do not invent facts."
            )
        if self.step == "generate":
            fmt_hint = {
                "JSONL": "Output valid JSON objects, one per line (JSONL), using the required JSON keys, with no markdown code fences or prose.",
                "JSON": "Output a valid JSON array of objects using the required JSON keys, with no markdown code fences or prose.",
                "CSV": "Output valid CSV rows matching the required CSV columns, with no markdown code fences or prose.",
            }[self.format]
            return (
                f"Extract 1 to 3 NEW records in {self.format} format strictly from the supplied PDF chunk. "
                f"{fmt_hint} Use only facts and code from this chunk. If the chunk has no substantive content (e.g. cover, copyright, or table of contents), output only SKIP."
            )
        return (
            "Validate the generated dataset against the supplied PDF source excerpt. "
            "Check format validity, schema consistency, grounding in the source text, empty fields, and duplicates. "
            "Start with 'Status: PASS' or 'Status: NEEDS_REVIEW', then list concise bullet-point findings."
        )


class ExtractPdfRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    filename: str = Field(min_length=1, max_length=255)
    data_base64: str = Field(min_length=1)


class BudgetState(BaseModel):
    total_tokens: int = Field(40000, ge=1000, le=500000)
    consumed_tokens: int = 0
    reserved_tokens: int = Field(4000, ge=0, le=100000)
    remaining_tokens: int = 40000
    calls: int = 0


class DocumentManifest(BaseModel):
    id: str
    hash: str
    filename: str
    pages: int
    index_status: Literal["pending", "complete", "failed"] = "complete"
    ocr_needed: bool = False
    sections: list[dict] = Field(default_factory=list)
    concepts: list[str] = Field(default_factory=list)
    knowledge: dict = Field(default_factory=dict)
    metadata: dict = Field(default_factory=dict)


class WorkflowState(BaseModel):
    phase: Literal[
        "INIT",
        "INDEXED",
        "ANALYZED",
        "RECOMMENDED",
        "PLANNED",
        "PREVIEW",
        "GENERATING",
        "PAUSED",
        "COMPLETED",
        "FAILED",
    ] = "INIT"
    completed_steps: list[str] = Field(default_factory=list)
    pending_steps: list[str] = Field(default_factory=list)
    current_step: str | None = None
    selected_dataset_type: str | None = None


class ProgressState(BaseModel):
    target_examples: int = Field(100, ge=1, le=2000)
    batch_size: int = Field(10, ge=1, le=50)
    preview_size: int = Field(5, ge=1, le=20)
    max_retries: int = Field(2, ge=0, le=5)
    generated: int = 0
    accepted: int = 0
    rejected: int = 0
    last_completed_batch: int = 0
    next_chunk_index: int = 0


class DatasetJobCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    conversation_id: UUID
    doc_hash: str = Field(min_length=8, max_length=128)
    selected_dataset_type: str = Field(min_length=1, max_length=255)
    prompt: str = Field(min_length=1, max_length=8000)
    format: Literal["JSONL", "JSON", "CSV"] = "JSONL"
    target_examples: int = Field(100, ge=1, le=2000)
    batch_size: int = Field(10, ge=1, le=50)
    total_tokens: int = Field(40000, ge=1000, le=500000)
    reserved_tokens: int = Field(4000, ge=0, le=100000)


class DatasetJobStepRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["preview", "generate_batch", "pause", "resume"] = "generate_batch"
    settings: Settings = Field(default_factory=Settings)


class DatasetJob(BaseModel):
    job_id: str
    conversation_id: UUID
    objective: str = "Generate a dataset from a PDF"
    document: DocumentManifest
    workflow: WorkflowState = Field(default_factory=WorkflowState)
    progress: ProgressState = Field(default_factory=ProgressState)
    budget: BudgetState = Field(default_factory=BudgetState)
    prompt: str = ""
    format: Literal["JSONL", "JSON", "CSV"] = "JSONL"
    plan: dict = Field(default_factory=dict)
    recommendations: list[dict] = Field(default_factory=list)
    preview_examples: list[dict] = Field(default_factory=list)
    accepted_examples: list[dict] = Field(default_factory=list)
    rejected_examples: list[dict] = Field(default_factory=list)
    artifacts: list[dict] = Field(default_factory=list)
    errors: list[dict] = Field(default_factory=list)
    knowledge_graph: dict = Field(
        default_factory=lambda: {"status": "pending", "nodes": 0, "edges": 0}
    )
    tool_execution: dict = Field(
        default_factory=lambda: {"executions": 0, "passed": 0, "failed": 0}
    )
    dataset_quality: dict = Field(
        default_factory=lambda: {
            "coverage": 0.0,
            "duplicates": 0,
            "quality_status": "pending",
        }
    )
    resources: dict = Field(
        default_factory=lambda: {
            "tokens_consumed": 0,
            "tokens_remaining": 40000,
            "elapsed_seconds": 0.0,
            "memory_status": "normal",
        }
    )
    status: Literal["pending", "running", "paused", "completed", "failed"] = "pending"
    updated_at: float


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid")
    conversation_id: UUID
    mode: Mode
    text: str = Field(min_length=1, max_length=14000)
    settings: Settings = Field(default_factory=Settings)
    form: EmailForm | AnalysisForm | DatasetForm | None = Field(None, discriminator="mode")
    soul_revision: int | None = Field(None, ge=0)
    regenerate: bool = False
    variation: int = Field(0, ge=0, le=100)

    @model_validator(mode="after")
    def matching_form(self):
        if self.form and self.form.mode != self.mode:
            raise ValueError("Form and operating mode must match.")
        return self

    @field_validator("text")
    @classmethod
    def meaningful(cls, text):
        if not text.strip():
            raise ValueError("Enter a message first.")
        return text.strip()


class Action(str, Enum):
    ACCEPT_INTERPRETATION = "ACCEPT_INTERPRETATION"
    REJECT_INTERPRETATION = "REJECT_INTERPRETATION"
    REQUEST_REINTERPRETATION = "REQUEST_REINTERPRETATION"
    REQUEST_EVALUATION = "REQUEST_EVALUATION"
    UPDATE_OBJECTIVE = "UPDATE_OBJECTIVE"
    REQUEST_CLARIFICATION = "REQUEST_CLARIFICATION"
    START_GENERATION = "START_GENERATION"
    REQUEST_REVISION = "REQUEST_REVISION"
    ACCEPT_RESPONSE = "ACCEPT_RESPONSE"
    STOP = "STOP"


class Evaluation(BaseModel):
    relevance_logit: float
    interpretation_relevant: bool | None
    evaluated_target: str
    response_relevance_logit: float | None
    checks: dict[str, bool | None]
    consistency: str
    objective_satisfaction: str
    findings: list[str]
    inference_ms: float
    processing_ms: float
    confidence: None = None


class Conversation(BaseModel):
    active_mode: Mode = "chat"
    current_objective: str | None = None
    topic: str | None = None
    intent: str | None = None
    constraints: dict = Field(default_factory=dict)
    conversation_summary: str | None = None
    chat_summary: str | None = None
    chat_compacted_count: int = 0
    pending_clarification: str | None = None
    current_interpretation: dict | None = None
    evaluation_results: dict | None = None
    generation_objective: str | None = None
    last_generated_response: str | None = None
    last_email: str | None = None
    mode_objectives: dict[str, str] = Field(default_factory=dict)
    mode_intents: dict[str, str] = Field(default_factory=dict)
    mode_topics: dict[str, str] = Field(default_factory=dict)
    iterations: int = 0
    status: str = "idle"
    history: list[dict] = Field(default_factory=list)

    def dialogue_history(self):
        """Keep SOUL exchanges in the transcript, outside task memory and compaction."""
        return [message for message in self.history if message.get("skill") not in ("bootstrap", "creator", "architecture")]

    def last_background_exchange(self, text):
        """The immediately preceding identity exchange can ground a chat follow-up."""
        if self.history and background_followup(text, self.history[-1]):
            return self.history[-2:]
        return []
