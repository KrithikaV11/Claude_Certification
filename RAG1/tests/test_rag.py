from src.chunker import chunk_document
from src.pdf_processor import DocumentRecord, PageRecord
from src.rag import INSUFFICIENT_INFO_MESSAGE, generate_answer
from src.retriever import HybridRetriever


def _build_retriever():
    doc = DocumentRecord(
        document_name="doc.pdf",
        pages=[PageRecord(page_number=1, text="Employees get 20 days of paid annual leave per year.")],
        status="indexed",
    )
    chunks = chunk_document(doc)
    return HybridRetriever(chunks)


def test_generate_answer_is_grounded_with_citations():
    retriever = _build_retriever()

    def stub_llm(system_prompt, user_prompt):
        assert "20 days" in user_prompt
        return "Employees get 20 days of paid annual leave per year."

    result = generate_answer(
        "How many days of leave do employees get?", retriever, llm_call=stub_llm
    )
    assert not result.fallback
    assert result.citations
    assert result.citations[0]["document_name"] == "doc.pdf"
    assert result.citations[0]["page_number"] == 1


def test_generate_answer_falls_back_when_context_is_irrelevant():
    retriever = _build_retriever()

    def stub_llm(system_prompt, user_prompt):
        raise AssertionError("LLM should not be called when nothing relevant is retrieved")

    result = generate_answer(
        "What is the capital of France?", retriever, llm_call=stub_llm, min_score=0.95
    )
    assert result.fallback
    assert result.answer == INSUFFICIENT_INFO_MESSAGE
    assert result.citations == []


def test_llm_returned_fallback_message_yields_no_citations():
    retriever = _build_retriever()

    def stub_llm(system_prompt, user_prompt):
        return INSUFFICIENT_INFO_MESSAGE

    result = generate_answer(
        "How many days of leave?", retriever, llm_call=stub_llm, min_score=0.0
    )
    assert result.fallback
    assert result.citations == []
