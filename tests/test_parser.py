import importlib.util
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "3_ingestion" / "parser.py"
spec = importlib.util.spec_from_file_location("ingestion_parser", MODULE_PATH)
parser = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parser)


def test_parse_filing_reads_header_and_body(tmp_path):
    filing = tmp_path / "AAPL_10Q_2025Q1_2025-05-02_full.txt"
    filing.write_text(
        "Company: Apple Inc.\nTicker: AAPL\nFiling Type: 10-Q\n"
        "Filing Date: 2025-05-02\n"
        + "=" * 60
        + "\nITEM 1. Financial Statements\nRevenue grew.",
        encoding="utf-8",
    )

    doc = parser.parse_filing(str(filing))

    assert doc["company"] == "Apple Inc."
    assert doc["ticker"] == "AAPL"
    assert doc["filing_type"] == "10-Q"
    assert "Revenue grew" in doc["text"]


def test_parse_filing_infers_metadata_from_filename_when_header_missing(tmp_path):
    filing = tmp_path / "MSFT_10K_2025-07-30_full.txt"
    filing.write_text("Annual report body", encoding="utf-8")

    doc = parser.parse_filing(str(filing))

    assert doc["ticker"] == "MSFT"
    assert doc["filing_type"] == "10-K (Annual Report)"
    assert doc["filing_date"] == "2025-07-30"
