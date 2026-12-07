"""Page-local Decimal checks for explicit subtotal and total rows and columns."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal, localcontext

from tianchi_table_recognition.models import TableGrid, TableSubtotalOutcome

_TOLERANCE = Decimal("0.01")
_AMOUNT = re.compile(r"[+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?")
_TOTAL_SUFFIX = re.compile(
    r"(小\s*计|合\s*计|总\s*计|\b(?:sub[\s-]*total|grand\s*total|total))"
    r"\s*(?:\((?:元|万元|亿元|USD|RMB|CNY)\))?\s*:?\s*$",
    re.I,
)
_OCR_NUMBER = re.compile(r"(?=.*[0-9])(?=.*[OoIl])[+()0-9OoIl.,-]+")
_IDENTIFIER = re.compile(
    r"编号|序号|编码|代码|日期|排名|名次|^(?:年份|年度|年)$|\b(?:id|no|year|date|code|rank|ranking)\b",
    re.I,
)
_NON_ADDITIVE = re.compile(
    r"率|百分比|占比|单价|均价|%|\b(?:rate|ratio|percent|unit price)\b",
    re.I,
)


def _total_label(text: str) -> str | None:
    match = _TOTAL_SUFFIX.search(text)
    return re.sub(r"[\s-]+", "", match[1].casefold()) if match else None


def _amount(text: str | None) -> Decimal | None:
    value = unicodedata.normalize("NFKC", text or "").strip()
    if value.startswith("(") and value.endswith(")"):
        value = "-" + value[1:-1]
    if not _AMOUNT.fullmatch(value):
        return None
    return Decimal(value.replace(",", ""))


@dataclass(frozen=True)
class SubtotalChecks:
    # Each equation holds operand cell indices followed by the printed total.
    relations: tuple[tuple[int, ...], ...]

    def suspects(self, table: TableGrid) -> list[int]:
        """Rank cells implicated by failures, preferring row/column intersections."""
        failed: Counter[int] = Counter()
        passed: Counter[int] = Counter()
        totals: set[int] = set()
        for relation in self.relations:
            values = [_amount(table.cells[i].text) for i in relation]
            numbers = [value for value in values if value is not None]
            with localcontext() as ctx:
                # Keep every printed digit even when integer/fraction widths differ.
                width = max(len(table.cells[i].text or "") for i in relation)
                ctx.prec = max(ctx.prec, 2 * width + len(str(len(values))) + 2)
                balanced = len(numbers) == len(values) and (
                    abs(sum(numbers[:-1], Decimal(0)) - numbers[-1]) <= _TOLERANCE
                )
            (passed if balanced else failed).update(relation)
            totals.add(relation[-1])
        if not failed:
            return []
        strongest = max(failed.values())
        return sorted(
            (index for index in failed if failed[index] == strongest),
            key=lambda i: (
                _amount(table.cells[i].text) is not None,
                passed[i],
                not table.cells[i].uncertain,
                i not in totals,
                i,
            ),
        )


def _axis_relations(
    labels: dict[int, str],
    numbers: dict[tuple[int, int], int],
    *,
    first: int,
    lanes: Iterable[int],
    continuation: bool = False,
) -> Iterable[tuple[int, ...]]:
    """Group detail positions between subtotal labels and across them for grand totals."""
    group_start = total_start = first
    for end, label in sorted(labels.items()):
        if label in {"总计", "grandtotal"}:
            start = first
        elif label in {"小计", "subtotal"}:
            start = group_start
        else:
            start = total_start
        group_start = end + 1
        if label not in {"小计", "subtotal"}:
            total_start = group_start
        if continuation and start == first:
            # A carried-forward total may include details on a preceding page.
            continue
        if end - start > len(numbers) + len(labels):
            continue  # Sparse or malformed coordinates cannot supply every operand.
        positions = [pos for pos in range(start, end) if pos not in labels]
        if not positions:
            continue
        for lane in lanes:
            indices = [numbers.get((pos, lane)) for pos in [*positions, end]]
            complete = tuple(i for i in indices if i is not None)
            if len(complete) == len(indices):
                yield complete


def check_subtotals(table: TableGrid, *, continuation: bool = False) -> SubtotalChecks:
    """Identify complete additive relations, so rereads must satisfy the original equations."""
    row_labels: dict[int, str] = {}
    col_labels: dict[int, str] = {}
    numbers: dict[tuple[int, int], int] = {}
    identifiers: set[int] = set()
    non_additive: set[int] = set()
    for cell in table.cells:
        if cell.row >= table.header_row_count:
            continue
        text = unicodedata.normalize("NFKC", cell.text or "").strip()
        label = _total_label(text)
        # Interpret an aggregate header only when it identifies one column.
        if cell.colspan == 1 and label is not None:
            col_labels[cell.col] = label
        covered = range(cell.col, cell.col + cell.colspan)
        if _IDENTIFIER.search(text):
            identifiers.update(c.col for c in table.cells if c.col in covered)
        if _NON_ADDITIVE.search(text):
            non_additive.update(c.col for c in table.cells if c.col in covered)

    first_numeric: dict[int, int] = {}
    misread: set[int] = set()
    for index, cell in enumerate(table.cells):
        if cell.row < table.header_row_count or cell.col in identifiers:
            continue
        text = unicodedata.normalize("NFKC", cell.text or "").strip()
        if cell.rowspan != 1 or cell.colspan != 1:
            continue
        if _amount(text) is None:
            if not _OCR_NUMBER.fullmatch(text):
                continue
            misread.add(index)
        first_numeric[cell.row] = min(cell.col, first_numeric.get(cell.row, cell.col))
        if cell.col not in non_additive:
            numbers[cell.row, cell.col] = index
    if not numbers:
        return SubtotalChecks(())

    for cell in table.cells:
        if cell.rowspan == 1 and cell.col < first_numeric.get(cell.row, -1):
            text = unicodedata.normalize("NFKC", cell.text or "")
            label = _total_label(text)
            if label is not None:
                row_labels[cell.row] = label
    vertical = _axis_relations(
        row_labels,
        numbers,
        first=table.header_row_count,
        lanes={c for _, c in numbers},
        continuation=continuation,
    )
    horizontal = _axis_relations(
        col_labels,
        {(c, r): index for (r, c), index in numbers.items()},
        first=min(first_numeric.values()),
        lanes=first_numeric.keys(),
    )
    # One digit/letter substitution can be located using its numeric peers.
    return SubtotalChecks(
        tuple(
            relation
            for relation in (*vertical, *horizontal)
            if len(misread.intersection(relation)) <= 1
        )
    )


@dataclass
class TableSubtotalReview:
    """Keep trial readings separate from the last accepted view of a located table."""

    checks: SubtotalChecks
    accepted: TableGrid
    suspects: list[int]
    initial_passed: bool
    final_passed: bool

    @classmethod
    def start(cls, table: TableGrid, *, continuation: bool) -> TableSubtotalReview | None:
        checks = check_subtotals(table, continuation=continuation)
        if not checks.relations:
            return None
        suspects = checks.suspects(table)
        return cls(checks, table, suspects, not suspects, not suspects)

    def outcome(self, page_index: int) -> TableSubtotalOutcome:
        return TableSubtotalOutcome(
            page_index=page_index,
            table_id=self.accepted.table_id,
            initial_passed=self.initial_passed,
            final_passed=self.final_passed,
        )

    def consider(self, trial: TableGrid) -> TableGrid:
        self.suspects = self.checks.suspects(trial)
        if not self.suspects:
            self.accepted = trial
            self.final_passed = True
        return self.accepted
