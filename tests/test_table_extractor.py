from conftest import load_module_from_path


extract = load_module_from_path("extraction_extract", "2_extraction/extract.py")
classify_table = extract.classify_table
extract_tables_from_document = extract.extract_tables_from_document
is_table_line = extract.is_table_line
looks_like_footer = extract.looks_like_footer
parse_header_and_body = extract.parse_header_and_body
split_pipe_row = extract.split_pipe_row


def test_split_pipe_row_preserves_internal_blanks():
    assert split_pipe_row("Net income | $ | 24,780 |  |") == [
        "Net income",
        "$",
        "24,780",
        "",
    ]


def test_parse_header_and_body():
    metadata, body, line_number = parse_header_and_body(
        "Company: Example Co\nTicker: EX\n" + "=" * 60 + "\nA | B"
    )
    assert metadata["ticker"] == "EX"
    assert "A | B" in body
    assert line_number == 3


def test_classify_balance_sheet():
    rows = [["Current assets", "100"], ["Total assets", "250"]]
    assert classify_table("CONDENSED CONSOLIDATED BALANCE SHEETS", rows) == "balance_sheet"


def test_rejects_collapsed_narrative_with_page_footer_pipes():
    narrative = ("Long narrative sentence about business and risk factors. " * 200) + "Apple Inc. | 10-K | 12"
    assert not is_table_line(narrative)
    assert is_table_line("Net income | $ | 24,780 |  | $ | 23,636")


def test_footer_detection_is_narrow():
    assert looks_like_footer("69 | |2024 Form 10-K |  |")
    assert not looks_like_footer("Form 10-K filing fees | $ | 125 | $ | 100")


def test_valid_single_row_financial_schedule_is_kept_but_checkbox_is_not():
    text = (
        "Company: Example Co\nTicker: EX\nFiling Type: 10-K\n"
        + "=" * 60
        + "\n(MARK ONE) |\n"
        + "The anticipated annual amortization expense is as follows:\n"
        + "Anticipated annual amortization expense | $ | 7.3 | $ | 6.7\n"
    )
    tables = extract_tables_from_document(text, "EX_10K.txt")
    assert len(tables) == 1
    assert tables[0].row_count == 1
    assert tables[0].quality_flags == "single_row"
    assert tables[0].filing_type == "10-K"


def test_page_footer_bridges_continuation_and_line_numbers_are_physical():
    text = (
        "Company: Example Co\nTicker: EX\n"
        + "=" * 60
        + "\nRevenue table:\n"
        + "Product | 2025 | 2024\n"
        + "Widgets | 10 | 9\n"
        + "Example Co | 2024 Form 10-K | 42\n"
        + "Services | 8 | 7\n"
    )
    table = extract_tables_from_document(text, "EX.txt")[0]
    assert table.row_count == 3
    assert table.start_line == 6
    assert table.end_line == 9
    assert table.category == "revenue_detail"


def test_comprehensive_income_wins_over_income_statement():
    rows = [["Net income", "100"], ["Other comprehensive income", "5"]]
    assert classify_table("Statements of Comprehensive Income", rows) == "comprehensive_income"


def test_report_period_is_inferred_from_sec_document_url():
    text = (
        "Company: Example Co\nTicker: EX\nFiling Type: 10-K\n"
        "URL: https://www.sec.gov/Archives/example/ex-20241231.htm\n"
        + "=" * 60
        + "\nSchedule:\nLabel | 2024 | 2023\nRevenue | 10 | 9\n"
    )
    table = extract_tables_from_document(text, "EX.txt")[0]
    assert table.report_period == "2024-12-31"
    assert "report_period_inferred" in table.quality_flags
