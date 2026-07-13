import importlib.util
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "3_ingestion" / "chunker.py"
spec = importlib.util.spec_from_file_location("ingestion_chunker", MODULE_PATH)
chunker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chunker)


def test_chunk_records_adds_offsets_and_section_labels():
    text = "ITEM 1 Business\n" + ("Revenue and operations. " * 80) + "\n\nITEM 1A Risk Factors\nRisk text."

    chunks = chunker.chunk_records(text, chunk_size=300, chunk_overlap=40)

    assert len(chunks) > 1
    assert chunks[0]["chunk_id"] == 0
    assert chunks[0]["section"] == "ITEM 1"
    assert chunks[0]["char_start"] >= 0
    assert chunks[0]["char_end"] > chunks[0]["char_start"]
