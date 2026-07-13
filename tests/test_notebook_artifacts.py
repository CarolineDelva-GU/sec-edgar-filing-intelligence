import nbformat

from conftest import ROOT


def test_deep_dive_notebook_and_report_artifacts_exist():
    notebook = ROOT / "8_notebooks" / "sec_filing_intelligence_deep_dive.ipynb"
    html_report = ROOT / "8_notebooks" / "outputs" / "sec_filing_intelligence_deep_dive.html"
    markdown_report = ROOT / "8_notebooks" / "outputs" / "sec_filing_intelligence_deep_dive.md"
    figures = list((ROOT / "8_notebooks" / "outputs" / "figures").glob("*.png"))
    tables = list((ROOT / "8_notebooks" / "outputs" / "tables").glob("*.csv"))

    assert notebook.exists()
    assert html_report.exists()
    assert markdown_report.exists()
    assert len(figures) >= 8
    assert len(tables) >= 10

    nb = nbformat.read(notebook, as_version=4)
    notebook_text = "\n".join(cell.source for cell in nb.cells)

    assert "Raw Filing Corpus" in notebook_text
    assert "Structured Tables and Facts" in notebook_text
    assert "Unstructured Corpus and Vector Index" in notebook_text
    assert "Presentation-Ready Conclusions" in notebook_text


def test_pipeline_overview_table_contains_current_layers():
    overview = ROOT / "8_notebooks" / "outputs" / "tables" / "pipeline_overview.csv"
    text = overview.read_text(encoding="utf-8")

    assert "Raw filings" in text
    assert "Structured facts" in text
    assert "Unstructured chunks" in text
    assert "Vector indexed chunks" in text
