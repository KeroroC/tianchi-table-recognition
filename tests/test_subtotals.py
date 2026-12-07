"""Synthetic page-local row and column subtotal contracts."""

from tests.fixtures_factory import synthetic_grid
from tianchi_table_recognition.subtotals import check_subtotals


def test_row_and_column_discrepancies_point_to_one_detail_cell() -> None:
    table = synthetic_grid(
        [
            ["项目", "一月", "二月", "Total"],
            ["甲", "19", "20", "30"],
            ["乙", "30", "40", "70"],
            ["合计", "40", "60", "100"],
        ]
    )
    checks = check_subtotals(table)
    assert len(checks.relations) == 6
    assert checks.suspects(table) == [5]


def test_subtotal_groups_and_grand_total_use_detail_rows_exactly_once() -> None:
    table = synthetic_grid(
        [
            ["组", "金额"],
            ["甲", "1,100.33"],
            ["乙", "(100.00)"],
            ["小计", "1,000.34"],
            ["丙", "100.33"],
            ["Subtotal", "100.33"],
            ["总计", "1,100.66"],
        ]
    )
    checks = check_subtotals(table)
    assert len(checks.relations) == 3
    assert checks.suspects(table) == []
    # A wrong grand total must fail independently of the two balanced subtotals.
    table.cells[-1] = table.cells[-1].model_copy(update={"text": "1100.68"})
    assert checks.suspects(table)[0] == len(table.cells) - 1


def test_skips_incomplete_relations_and_percentages() -> None:
    table = synthetic_grid(
        [
            ["项目", "说明", "同比", "编号"],
            ["甲", "正常", "12%", "001"],
            ["乙", "10", "10%", "002"],
            ["合计", "30", "20%", "010"],
        ]
    )
    assert not check_subtotals(table).relations


def test_numeric_year_headings_are_additive_but_identifier_columns_are_not() -> None:
    table = synthetic_grid(
        [
            ["序号", "项目", "2023年度", "2024年度"],
            ["01", "甲", "20", "15"],
            ["02", "乙", "10", "20"],
            ["", "合计", "30", "35"],
        ]
    )
    checks = check_subtotals(table)
    assert len(checks.relations) == 2
    assert checks.suspects(table) == []


def test_literal_total_in_a_notes_column_does_not_define_a_total_row() -> None:
    table = synthetic_grid(
        [
            ["姓名", "年龄", "备注"],
            ["张三", "18", "新生"],
            ["李四", "20", "Total"],
        ]
    )
    assert not check_subtotals(table).relations


def test_quantity_times_unit_price_is_not_a_horizontal_sum() -> None:
    table = synthetic_grid(
        [
            ["项目", "数量", "单价", "合计"],
            ["甲", "2", "10", "20"],
            ["乙", "3", "15", "45"],
        ]
    )
    assert not check_subtotals(table).relations
