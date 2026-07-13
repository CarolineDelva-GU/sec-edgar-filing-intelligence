"""Golden evaluation questions for hybrid SEC retrieval.

These cases test facets rather than exact prose. That makes them stable enough
for retrieval evaluation while still checking the things we care about:
company routing, evidence type selection, SEC section/category targeting, and
whether expected concepts appear in retrieved evidence.
"""

GOLDEN_QUESTIONS = [
    {
        "id": "aapl_revenue_drivers",
        "question": "What were the main drivers of AAPL revenue growth?",
        "expected_tickers": ["AAPL"],
        "expected_source_types": ["structured", "unstructured"],
        "expected_categories": ["revenue_detail"],
        "expected_sections": ["ITEM 7"],
        "expected_terms": ["revenue", "net sales", "services", "iphone"],
    },
    {
        "id": "msft_cloud_growth",
        "question": "What did MSFT say about cloud revenue growth?",
        "expected_tickers": ["MSFT"],
        "expected_source_types": ["structured", "unstructured"],
        "expected_categories": ["revenue_detail"],
        "expected_sections": ["ITEM 7"],
        "expected_terms": ["cloud", "azure", "revenue", "growth"],
    },
    {
        "id": "aapl_msft_revenue_comparison",
        "question": "Compare AAPL and MSFT revenue growth and explain the drivers.",
        "expected_tickers": ["AAPL", "MSFT"],
        "expected_source_types": ["structured", "unstructured"],
        "expected_categories": ["revenue_detail"],
        "expected_sections": ["ITEM 7"],
        "expected_terms": ["revenue", "growth"],
    },
    {
        "id": "tsla_warranty_risks",
        "question": "What risks did TSLA disclose about warranty or automotive operations?",
        "expected_tickers": ["TSLA"],
        "expected_source_types": ["unstructured"],
        "expected_sections": ["ITEM 1A"],
        "expected_terms": ["risk", "warranty", "automotive"],
    },
    {
        "id": "xom_cash_flow_capex",
        "question": "What does XOM say about cash flow or capital expenditures?",
        "expected_tickers": ["XOM"],
        "expected_source_types": ["structured", "unstructured"],
        "expected_categories": ["cash_flow"],
        "expected_sections": ["ITEM 2"],
        "expected_terms": ["cash flow", "capital", "expenditures"],
    },
    {
        "id": "pfe_income_taxes",
        "question": "What income tax information is available for PFE?",
        "expected_tickers": ["PFE"],
        "expected_source_types": ["structured"],
        "expected_categories": ["income_taxes"],
        "expected_terms": ["tax", "income taxes"],
    },
    {
        "id": "unh_segments",
        "question": "What segment information does UNH disclose?",
        "expected_tickers": ["UNH"],
        "expected_source_types": ["structured", "unstructured"],
        "expected_categories": ["segments"],
        "expected_sections": ["ITEM 2"],
        "expected_terms": ["segment", "optum", "unitedhealthcare"],
    },
    {
        "id": "jpm_debt",
        "question": "What debt information is available for JPM?",
        "expected_tickers": ["JPM"],
        "expected_source_types": ["structured"],
        "expected_categories": ["debt"],
        "expected_terms": ["debt", "borrowings", "capital"],
    },
]
