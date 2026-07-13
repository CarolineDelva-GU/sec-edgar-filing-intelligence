import importlib.util
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "3_ingestion" / "cleaner.py"
spec = importlib.util.spec_from_file_location("ingestion_cleaner", MODULE_PATH)
cleaner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cleaner)


def test_clean_text_preserves_sections_and_removes_page_furniture():
    text = (
        "Apple Inc. | 10-K | 12\n"
        "Item 1. Business   overview\n"
        "https://example.com/noise\n\n\n"
        "Item 1A. Risk Factors"
    )

    cleaned = cleaner.clean_text(text)

    assert "Apple Inc. | 10-K | 12" not in cleaned
    assert "https://example.com" not in cleaned
    assert "ITEM 1 Business overview" in cleaned
    assert "ITEM 1A Risk Factors" in cleaned
