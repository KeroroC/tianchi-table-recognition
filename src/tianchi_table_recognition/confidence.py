"""Layer 6 confidence assessment and independent voting over the accepted table evidence."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from tianchi_table_recognition.gateway import BudgetExceededError, ComplianceError, ModelGateway
from tianchi_table_recognition.locator import LocatedContext, TableLocator, build_located_payload
from tianchi_table_recognition.models import (
    AnswerFormat,
    ConfidenceDecision,
    ConfidenceLevel,
    ModelRole,
    PageArtifact,
    Question,
    QuestionResult,
    QuestionType,
    SolverPath,
    VerificationMode,
    VoteFallback,
)
from tianchi_table_recognition.preprocessing import PreparedPage
from tianchi_table_recognition.rerecognition import has_high_risk_marker
from tianchi_table_recognition.sandbox import (
    DEFAULT_THINKING_CODEGEN_SYSTEM_PROMPT,
    PythonSandbox,
    extract_python_code,
)
from tianchi_table_recognition.structure import (
    DEFAULT_STRUCTURE_VISION_SYSTEM_PROMPT,
    select_vision_images,
)
from tianchi_table_recognition.validator import (
    AnswerValidator,
    ValidationResult,
    normalize_ballot,
    vote_output_unit,
)


def _assess(
    question: Question,
    result: QuestionResult,
    source: LocatedContext,
    mode: VerificationMode,
) -> ConfidenceDecision:
    cells = [cell for item in source.tables for cell in item.table.cells]
    uncertain = sum(cell.uncertain or cell.text is None for cell in cells)
    ratio = uncertain / len(cells) if cells else None
    severe = []
    caution = []
    if ratio is None:
        severe.append("missing_table_cells")
    elif ratio >= 0.25:
        severe.append("high_uncertain_cell_ratio")
    elif uncertain:
        caution.append("uncertain_cells")
    if result.status != "ok" or result.validation_errors:
        severe.append("primary_answer_failed")
    if any(not check.final_passed for check in result.subtotal_checks):
        severe.append("subtotal_mismatch")
    if result.fallback_no_python:
        severe.append("sandbox_fallback")
    elif result.python_retry_count:
        caution.append("sandbox_repaired")
    if result.json_repaired:
        caution.append("json_repaired")
    if result.local_rerecognition_skip_reason:
        severe.append(f"rerecognition_{result.local_rerecognition_skip_reason}")
    elif result.local_rerecognition_attempts:
        caution.append(
            "rerecognition_corrected"
            if result.local_rerecognition_corrected
            else "rerecognition_attempted"
        )
    if result.solver_path == SolverPath.STRUCTURE_VISION_VERIFY:
        caution.append("structure_requires_image")
    if (
        question.question_type != QuestionType.STRUCTURE
        and question.answer_format == AnswerFormat.NUMBER
        and (
            question.question_type == QuestionType.THINKING
            or has_high_risk_marker(
                f"{question.question} {question.table_hint or ''} {result.raw_answer or ''}"
            )
            or any(
                has_high_risk_marker(cell.text or "")
                for item in source.tables
                for cell in item.table.cells
                if cell.row < item.table.header_row_count
            )
        )
    ):
        caution.append("high_risk_number")
    level = ConfidenceLevel.HIGH
    if severe:
        level = ConfidenceLevel.LOW
    elif caution:
        level = ConfidenceLevel.MEDIUM
    return ConfidenceDecision(
        level=level,
        reasons=tuple(severe + caution) or ("validated_clean_evidence",),
        uncertain_cell_ratio=ratio,
        mode=mode,
    )


def _select_ballot(
    question: Question,
    primary: QuestionResult,
    samples: Sequence[ValidationResult | None],
    fallback: VoteFallback,
    roles: tuple[ModelRole, ModelRole],
    output_unit: str | None,
) -> tuple[int, bool | None, str | None]:
    """Return the selected ballot index (zero is primary) and strict majority outcome."""
    if not samples:
        return 0, None, primary.answer
    answers = [primary.answer if primary.status == "ok" else None]
    answers.extend(sample.answer if sample and sample.is_valid else None for sample in samples)
    raw_answers = [primary.raw_answer, *(s.raw_answer if s else None for s in samples)]
    ballots = [
        normalize_ballot(question, answer, raw, output_unit) if answer is not None else None
        for answer, raw in zip(answers, raw_answers, strict=True)
    ]
    keys = [ballot[0] if ballot is not None else None for ballot in ballots]
    for index, ballot in enumerate(ballots):
        if ballot is not None and keys.count(ballot[0]) * 2 > len(keys):
            return index, True, ballot[1]

    # Primary extract/thinking/vision answers already use their modality's flagship.
    # Deterministic counts have no model, so prefer a valid flagship sample in that case.
    if fallback == VoteFallback.VERIFIER:
        preference = [1, 0, 2]
    else:
        flagship = roles[-1]
        primary_role = (
            None if primary.solver_path == SolverPath.STRUCTURE_DETERMINISTIC else flagship
        )
        ballot_roles = (primary_role, *roles)
        preference = sorted(range(len(answers)), key=lambda i: ballot_roles[i] != flagship)
    for index in preference:
        if index < len(ballots) and (ballot := ballots[index]) is not None:
            return index, False, ballot[1]
    return 0, False, primary.answer


def verification_roles(
    mode: VerificationMode, visual: bool, model_for_role: Callable[[ModelRole], str]
) -> tuple[ModelRole, ModelRole]:
    """Return the independent verifier and flagship roles for this evidence type."""
    flagship = ModelRole.VISION_VERIFY if visual else ModelRole.TEXT_REASON
    if mode != VerificationMode.CROSS_MODEL:
        return flagship, flagship
    alternates = (
        (ModelRole.VISION_TRIAGE, ModelRole.VISION_EXTRACT)
        if visual
        else (ModelRole.VISION_VERIFY,)
    )
    for role in alternates:
        if model_for_role(role).strip() != model_for_role(flagship).strip():
            return role, flagship
    raise ValueError(f"cross-model verification requires a distinct Qwen verifier for {flagship}")


class ConfidenceRouter:
    def __init__(
        self,
        gateway: ModelGateway,
        locator: TableLocator,
        mode: VerificationMode,
        fallback: VoteFallback,
        sandbox: PythonSandbox,
    ) -> None:
        self._sandbox = sandbox
        self._gateway = gateway
        self._locator = locator
        self._mode = mode
        self._fallback = fallback
        # Extra ballots have a fixed call budget; only deterministic repairs are allowed.
        self._validator = AnswerValidator()

    def review(
        self,
        question: Question,
        result: QuestionResult,
        pages: Sequence[PageArtifact],
        evidence: Sequence[PageArtifact],
        preserved_pages: Sequence[PreparedPage],
    ) -> QuestionResult:
        source = self._locator.locate(question, pages)
        decision = _assess(question, result, source, self._mode)
        if self._mode == VerificationMode.OFF or decision.level == ConfidenceLevel.HIGH:
            return result.model_copy(update={"confidence": decision})

        located = source if evidence is pages else self._locator.locate(question, evidence)
        context = build_located_payload(located)
        prompt = context.format_user_prompt(question)
        system_prompt = (
            "Independently solve the question from the supplied tables and page context. "
            "Return only the answer in the requested format."
        )
        images = []
        visual = question.question_type == QuestionType.STRUCTURE
        if question.question_type == QuestionType.THINKING:
            system_prompt = DEFAULT_THINKING_CODEGEN_SYSTEM_PROMPT
        elif visual:
            images = select_vision_images(located, preserved_pages)
            if not images:
                decision = decision.model_copy(
                    update={"reasons": (*decision.reasons, "missing_verification_images")}
                )
                return result.model_copy(update={"confidence": decision})
            system_prompt = DEFAULT_STRUCTURE_VISION_SYSTEM_PROMPT
        samples: list[ValidationResult | None] = []
        budget_stop = None
        unit = (
            vote_output_unit(question, located)
            if question.answer_format == AnswerFormat.NUMBER
            else None
        )
        roles = verification_roles(self._mode, visual, self._gateway.model_for_role)
        for role in roles:
            try:
                response = self._gateway.invoke(
                    model_role=role,
                    optional=True,
                    stage="stage2_confidence_vote",
                    question_id=question.id,
                    document_key=question.document_key,
                    temperature=0.7,
                    system_prompt=system_prompt,
                    images=images,
                    user_prompt=prompt,
                )
                raw_answer: str | None = response.content
                if question.question_type == QuestionType.THINKING:
                    calculation = self._sandbox.execute(
                        extract_python_code(response.content),
                        context=context.sandbox_input(question),
                    )
                    raw_answer = calculation.answer if calculation.ok else None
                sample = (
                    self._validator.validate(
                        question, raw_answer, artifact=located, ballot_unit=unit
                    )
                    if raw_answer is not None
                    else None
                )
            except BudgetExceededError as exc:
                budget_stop = exc.reason
                break
            except ComplianceError:
                raise
            except Exception:
                sample = None
            samples.append(sample)

        selected, majority, answer = _select_ballot(
            question, result, samples, self._fallback, roles, unit
        )
        if selected:
            winner = samples[selected - 1]
            assert winner is not None and winner.is_valid
            path = SolverPath.CONFIDENCE_VOTE
            if question.question_type == QuestionType.THINKING:
                path = SolverPath.THINKING_PYTHON
            elif images:
                path = SolverPath.STRUCTURE_VISION_VERIFY
            result = result.model_copy(
                update={
                    "solver_path": path,
                    "fallback_no_python": False,
                    "vision_verified": bool(images) or result.vision_verified,
                    "raw_answer": winner.raw_answer,
                    "status": "ok",
                    "error": None,
                    "validation_errors": (),
                    "json_repaired": winner.repaired,
                }
            )
        decision = decision.model_copy(
            update={
                "additional_samples": len(samples),
                "majority": majority,
                "selected_sample": selected,
                "warning": "low_self_consistency" if majority is False else None,
                "budget_stop": budget_stop,
            }
        )
        return result.model_copy(update={"confidence": decision, "answer": answer})
