"""Stage 2 question-type routing, extract, thinking (Decimal Python sandbox), and structure."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial

from tianchi_table_recognition.confidence import ConfidenceRouter
from tianchi_table_recognition.gateway import BudgetExceededError, ComplianceError, ModelGateway
from tianchi_table_recognition.locator import TableLocator, build_located_payload
from tianchi_table_recognition.models import (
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
from tianchi_table_recognition.rerecognition import LocalRerecognizer
from tianchi_table_recognition.sandbox import (
    DEFAULT_THINKING_CODEGEN_SYSTEM_PROMPT,
    PythonSandbox,
    SandboxResult,
    extract_python_code,
)
from tianchi_table_recognition.structure import StructureSolver
from tianchi_table_recognition.validator import AnswerValidator, validate_and_build_result

DEFAULT_EXTRACT_SYSTEM_PROMPT = (
    "You are an accurate table QA assistant. Answer strictly from the provided "
    "table grid and page context. Return only the final answer value with no "
    "explanation or markdown code fences."
)

DEFAULT_THINKING_FALLBACK_SYSTEM_PROMPT = (
    "You are an accurate table reasoning assistant. Answer strictly from the provided "
    "table grid and page context. Return only the final answer value with no "
    "explanation or markdown code fences."
)


class ExtractSolver:
    """Stage 2 solver for extract Questions using ModelRole.TEXT_REASON."""

    STAGE_NAME = "stage2_extract"

    def __init__(
        self,
        gateway: ModelGateway,
        *,
        system_prompt: str = DEFAULT_EXTRACT_SYSTEM_PROMPT,
        validator: AnswerValidator | None = None,
        locator: TableLocator | None = None,
    ) -> None:
        self._gateway = gateway
        self._system_prompt = system_prompt
        self._validator = validator or AnswerValidator(gateway=gateway)
        self._locator = locator or TableLocator()

    def solve(
        self,
        question: Question,
        artifacts: PageArtifact | Sequence[PageArtifact],
    ) -> QuestionResult:
        """Solve a single extract Question using located page-atomic PageArtifacts."""
        if question.question_type != QuestionType.EXTRACT:
            return QuestionResult(
                question_id=question.id,
                document_key=question.document_key,
                question_type=question.question_type,
                answer_format=question.answer_format,
                status="failed",
                error=(
                    f"Unsupported question_type={question.question_type.value!r} "
                    "for ExtractSolver."
                ),
                solver_path=SolverPath.EXTRACT,
            )

        artifact_list = [artifacts] if isinstance(artifacts, PageArtifact) else list(artifacts)
        located = self._locator.locate(question, artifact_list)
        prompt_context = build_located_payload(located)
        user_prompt = prompt_context.format_user_prompt(question)

        try:
            response = self._gateway.invoke(
                model_role=ModelRole.TEXT_REASON,
                system_prompt=self._system_prompt,
                user_prompt=user_prompt,
                stage=self.STAGE_NAME,
                document_key=question.document_key,
                question_id=question.id,
            )
            return validate_and_build_result(
                validator=self._validator,
                question=question,
                raw_answer=response.content,
                artifact=located,
                solver_path=SolverPath.EXTRACT,
            )
        except (ComplianceError, BudgetExceededError):
            raise
        except Exception as exc:
            return QuestionResult(
                question_id=question.id,
                document_key=question.document_key,
                question_type=question.question_type,
                answer_format=question.answer_format,
                status="failed",
                error=str(exc),
                solver_path=SolverPath.EXTRACT,
            )


class ThinkingSolver:
    """Stage 2 solver for thinking Questions using AST-sandboxed Decimal Python + fallback."""

    CODEGEN_STAGE = "stage2_thinking_codegen"
    REPAIR_STAGE = "stage2_thinking_codegen_repair"
    FALLBACK_STAGE = "stage2_thinking_fallback"

    def __init__(
        self,
        gateway: ModelGateway,
        *,
        codegen_system_prompt: str = DEFAULT_THINKING_CODEGEN_SYSTEM_PROMPT,
        fallback_system_prompt: str = DEFAULT_THINKING_FALLBACK_SYSTEM_PROMPT,
        validator: AnswerValidator | None = None,
        locator: TableLocator | None = None,
        sandbox: PythonSandbox | None = None,
        max_repair_attempts: int = 1,
    ) -> None:
        if max_repair_attempts < 0:
            raise ValueError("max_repair_attempts must be >= 0")
        self._gateway = gateway
        self._codegen_system_prompt = codegen_system_prompt
        self._fallback_system_prompt = fallback_system_prompt
        self._validator = validator or AnswerValidator(gateway=gateway)
        self._locator = locator or TableLocator()
        self._sandbox = sandbox or PythonSandbox()
        self._max_repair_attempts = max_repair_attempts

    def solve(
        self,
        question: Question,
        artifacts: PageArtifact | Sequence[PageArtifact],
    ) -> QuestionResult:
        """Generate Decimal Python script, run in sandbox with 1 repair retry, or fall back."""
        if question.question_type != QuestionType.THINKING:
            return QuestionResult(
                question_id=question.id,
                document_key=question.document_key,
                question_type=question.question_type,
                answer_format=question.answer_format,
                status="failed",
                error=(
                    f"Unsupported question_type={question.question_type.value!r} "
                    "for ThinkingSolver."
                ),
                solver_path=SolverPath.THINKING_PYTHON,
            )

        artifact_list = [artifacts] if isinstance(artifacts, PageArtifact) else list(artifacts)
        located = self._locator.locate(question, artifact_list)
        prompt_context = build_located_payload(located)
        base_prompt = prompt_context.format_user_prompt(question)
        sandbox_context = prompt_context.sandbox_input(question)

        retry_count = 0
        sandbox_result: SandboxResult | None = None
        last_code = ""

        try:
            codegen_response = self._gateway.invoke(
                model_role=ModelRole.TEXT_REASON,
                system_prompt=self._codegen_system_prompt,
                user_prompt=base_prompt,
                stage=self.CODEGEN_STAGE,
                document_key=question.document_key,
                question_id=question.id,
            )
            last_code = extract_python_code(codegen_response.content)
            sandbox_result = self._sandbox.execute(last_code, context=sandbox_context)

            while not sandbox_result.ok and retry_count < self._max_repair_attempts:
                retry_count += 1
                repair_prompt = "\n".join(
                    [
                        base_prompt,
                        f"PreviousCode:\n```python\n{last_code}\n```",
                        f"SandboxErrorType: {sandbox_result.error_type or 'unknown'}",
                        f"SandboxError: {sandbox_result.error or ''}",
                        f"SandboxStderr: {sandbox_result.stderr}",
                    ]
                )
                repair_response = self._gateway.invoke(
                    model_role=ModelRole.TEXT_REASON,
                    system_prompt=self._codegen_system_prompt,
                    user_prompt=repair_prompt,
                    stage=self.REPAIR_STAGE,
                    document_key=question.document_key,
                    question_id=question.id,
                )
                last_code = extract_python_code(repair_response.content)
                sandbox_result = self._sandbox.execute(last_code, context=sandbox_context)
        except (ComplianceError, BudgetExceededError):
            raise
        except Exception as exc:
            sandbox_result = SandboxResult(
                ok=False,
                error_type="runtime_error",
                error=str(exc),
            )

        if sandbox_result is not None and sandbox_result.ok and sandbox_result.answer is not None:
            return validate_and_build_result(
                validator=self._validator,
                question=question,
                raw_answer=sandbox_result.answer,
                artifact=located,
                solver_path=SolverPath.THINKING_PYTHON,
                fallback_no_python=False,
                python_retry_count=retry_count,
            )

        # Smoothly degrade to direct text reasoning after repair attempts are exhausted.
        try:
            fallback_response = self._gateway.invoke(
                model_role=ModelRole.TEXT_REASON,
                system_prompt=self._fallback_system_prompt,
                user_prompt=base_prompt,
                stage=self.FALLBACK_STAGE,
                document_key=question.document_key,
                question_id=question.id,
            )
            return validate_and_build_result(
                validator=self._validator,
                question=question,
                raw_answer=fallback_response.content,
                artifact=located,
                solver_path=SolverPath.FALLBACK_NO_PYTHON,
                fallback_no_python=True,
                python_retry_count=retry_count,
            )
        except (ComplianceError, BudgetExceededError):
            raise
        except Exception as exc:
            return QuestionResult(
                question_id=question.id,
                document_key=question.document_key,
                question_type=question.question_type,
                answer_format=question.answer_format,
                status="failed",
                error=str(exc),
                solver_path=SolverPath.FALLBACK_NO_PYTHON,
                fallback_no_python=True,
                python_retry_count=retry_count,
            )


class Stage2Router:
    """Dispatches Stage 2 Questions by normalized QuestionType to specialized solvers."""

    def __init__(
        self,
        gateway: ModelGateway,
        *,
        validator: AnswerValidator | None = None,
        locator: TableLocator | None = None,
        sandbox: PythonSandbox | None = None,
        rerecognizer: LocalRerecognizer | None = None,
        verification_mode: VerificationMode = VerificationMode.OFF,
        vote_fallback: VoteFallback = VoteFallback.PRIMARY,
    ) -> None:
        shared_validator = validator or AnswerValidator(gateway=gateway)
        shared_locator = locator or TableLocator()
        shared_sandbox = sandbox or PythonSandbox()
        self._confidence = ConfidenceRouter(
            gateway, shared_locator, verification_mode, vote_fallback, shared_sandbox,
        )
        self._rerecognizer = rerecognizer or LocalRerecognizer(
            gateway, locator=shared_locator, enabled=None,
        )
        self._extract_solver = ExtractSolver(
            gateway=gateway,
            validator=shared_validator,
            locator=shared_locator,
        )
        self._thinking_solver = ThinkingSolver(
            gateway=gateway,
            validator=shared_validator,
            locator=shared_locator,
            sandbox=shared_sandbox,
        )
        self._structure_solver = StructureSolver(
            gateway=gateway,
            validator=shared_validator,
            locator=shared_locator,
        )

    def solve(
        self,
        question: Question,
        artifacts: PageArtifact | Sequence[PageArtifact],
        *,
        preserved_pages: Sequence[PreparedPage] = (),
    ) -> QuestionResult:
        """Route a Question to extract, thinking, or structure Stage 2 solver."""
        text_solvers: dict[QuestionType, ExtractSolver | ThinkingSolver] = {
            QuestionType.EXTRACT: self._extract_solver,
            QuestionType.THINKING: self._thinking_solver,
        }
        text_solver = text_solvers.get(question.question_type)
        solve: Callable[[Question, PageArtifact | Sequence[PageArtifact]], QuestionResult]
        if text_solver is not None:
            solve = text_solver.solve
        elif question.question_type == QuestionType.STRUCTURE:
            solve = partial(self._structure_solver.solve, preserved_pages=preserved_pages)
        else:
            return QuestionResult(
                question_id=question.id,
                document_key=question.document_key,
                question_type=question.question_type,
                answer_format=question.answer_format,
                status="failed",
                error=f"Unsupported question_type={question.question_type!r}",
            )
        pages = [artifacts] if isinstance(artifacts, PageArtifact) else artifacts
        result, evidence = self._rerecognizer.refine_with_evidence(
            question=question,
            artifacts=pages,
            preserved_pages=preserved_pages,
            initial_result=solve(question, artifacts),
            re_solve=partial(solve, question),
        )
        return self._confidence.review(question, result, pages, evidence, preserved_pages)
