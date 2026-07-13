from retrieval.search import retrieve_chunks
from retrieval.generate import generate_answer
from retrieval.query_understanding import analyze_query


def build_context(retrieved_chunks):

    context = ""

    for chunk in retrieved_chunks:

        context += f"""
SOURCE:
[{chunk['company']} | {chunk['filing_type']} | Chunk {chunk['chunk_id']}]

{chunk['text']}

--------------------------------------------------
"""

    return context


def answer_question(
    question,
    index,
    chunks
):
    analysis = analyze_query(
        question
    )

    print("\nQuery Analysis:\n")
    print(analysis)

    retrieved_chunks = retrieve_chunks(
    query=question,
    companies=analysis["companies"],
    intent = analysis["intent"],
    index=index,
    chunks=chunks
    )

    context = build_context(
        retrieved_chunks
    )

    answer = generate_answer(
        question=question,
        context=context
    )

    return answer