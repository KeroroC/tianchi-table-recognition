"""Spatial alignment of Bailian OCR text with the VLM's cell geometry."""

from tianchi_table_recognition.models import TableCell, TableGrid
from tianchi_table_recognition.ocr import OcrResult, align_ocr_text


def test_dense_text_is_read_in_lines_and_assigned_once_to_its_spanning_cell() -> None:
    grid = TableGrid(
        table_id="t",
        row_count=3,
        col_count=3,
        cells=[
            TableCell(row=0, col=0, rowspan=2, colspan=2, bbox=[0, 0, 40, 20]),
            TableCell(row=0, col=2, bbox=[40, 0, 55, 10]),
            TableCell(row=1, col=2, bbox=[40, 10, 55, 20]),
            TableCell(row=2, col=0, text="guess", bbox=[0, 20, 20, 30]),
        ],
    )
    ocr = OcrResult.model_validate(
        {
            "words_info": [
                {"text": "007", "rotate_rect": [44, 6, 5, 12, 90]},
                {"text": "(net)", "rotate_rect": [12, 15, 18, 5, 0]},
                {"text": "USD", "rotate_rect": [30, 4, 12, 5, 0]},
                {"text": "Revenue", "rotate_rect": [11, 5, 20, 5, 0]},
                {"text": "0.03", "rotate_rect": [47, 15, 11, 5, 0]},
                {"text": "footer", "rotate_rect": [30, 45, 30, 5, 0]},
            ]
        }
    )

    cells = align_ocr_text([grid], ocr)[0].cells
    assert [c.text for c in cells] == ["Revenue USD\n(net)", "007", "0.03", None]
    assert [c.uncertain for c in cells] == [False, False, False, True]
    assert (cells[0].rowspan, cells[0].colspan, cells[0].bbox) == (2, 2, [0, 0, 40, 20])


def test_adjacent_fragments_keep_digits_and_punctuation_without_an_inserted_space() -> None:
    grid = TableGrid(
        table_id="t",
        row_count=1,
        col_count=1,
        cells=[
            TableCell(row=0, col=0, bbox=[0, 0, 65, 20]),
        ],
    )
    ocr = OcrResult.model_validate(
        {
            "words_info": [
                {"text": "007.50", "rotate_rect": [27, 10, 24, 10, 0]},
                {"text": "1,", "rotate_rect": [10, 10, 8, 10, 0]},
            ]
        }
    )
    assert align_ocr_text([grid], ocr)[0].cells[0].text == "1,007.50"


def test_cross_column_line_leaves_both_cells_uncertain_even_with_other_clear_text() -> None:
    grid = TableGrid(
        table_id="t",
        row_count=1,
        col_count=2,
        cells=[
            TableCell(row=0, col=0, bbox=[0, 0, 60, 20]),
            TableCell(row=0, col=1, bbox=[60, 0, 100, 20]),
        ],
    )
    ocr = OcrResult.model_validate(
        {
            "words_info": [
                {"text": "Revenue 123", "rotate_rect": [50, 5, 90, 8, 0]},
                {"text": "USD", "rotate_rect": [20, 15, 30, 8, 0]},
            ]
        }
    )
    cells = align_ocr_text([grid], ocr)[0].cells
    assert [(c.text, c.uncertain) for c in cells] == [("USD", True), (None, True)]


def test_short_value_column_is_not_absorbed_into_a_wider_label() -> None:
    grid = TableGrid(
        table_id="t",
        row_count=1,
        col_count=2,
        cells=[
            TableCell(row=0, col=0, bbox=[0, 0, 90, 10]),
            TableCell(row=0, col=1, bbox=[90, 0, 100, 10]),
        ],
    )
    ocr = OcrResult.model_validate(
        {
            "words_info": [
                {"text": "Total 9", "rotate_rect": [50, 5, 98, 6, 0]},
            ]
        }
    )
    assert [(c.text, c.uncertain) for c in align_ocr_text([grid], ocr)[0].cells] == [
        (None, True),
        (None, True),
    ]
