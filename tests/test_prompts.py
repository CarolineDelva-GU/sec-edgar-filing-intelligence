from conftest import ROOT


def test_hybrid_prompt_requires_peer_coverage_and_mitigation_discipline():
    prompt = (ROOT / "4_prompts" / "hybrid_answer_prompt.txt").read_text(encoding="utf-8")

    assert "explicitly cover each company represented in the evidence" in prompt
    assert "Do not say a represented company is missing" in prompt
    assert "distinguish clearly" in prompt
    assert "Do not present a risk exposure" in prompt
    assert "does not provide a detailed mitigation" in prompt
