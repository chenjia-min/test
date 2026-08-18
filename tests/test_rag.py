import json
from pathlib import Path

from app.rag.chunker import chunk_markdown, load_knowledge
from app.rag.service import DEFAULT_KNOWLEDGE_DIR, RAGService
from app.schemas.tools import SearchDocumentArgs
from app.tools.search_document import search_document


def test_four_business_documents_are_chunked() -> None:
    chunks = load_knowledge(DEFAULT_KNOWLEDGE_DIR)
    assert {chunk.source for chunk in chunks} == {
        "order_rules.md",
        "refund_rules.md",
        "member_rules.md",
        "sales_data_dictionary.md",
    }
    assert all(chunk.heading and chunk.text for chunk in chunks)


def test_chunk_ids_are_stable() -> None:
    path = DEFAULT_KNOWLEDGE_DIR / "refund_rules.md"
    assert [item.id for item in chunk_markdown(path)] == [item.id for item in chunk_markdown(path)]


def test_index_round_trip_and_retrieval(tmp_path: Path) -> None:
    service = RAGService(index_path=tmp_path / "index.json")
    assert service.build_index() >= 20
    reloaded = RAGService(index_path=tmp_path / "index.json")
    results = reloaded.search("未发货订单退款审核时间", top_k=3)
    assert results[0]["source"] == "refund_rules.md"
    assert any("24小时" in result["text"] for result in results)


def test_evaluation_cases_retrieve_expected_source(tmp_path: Path) -> None:
    cases_path = Path(__file__).parents[1] / "evaluations" / "rag_cases.jsonl"
    service = RAGService(index_path=tmp_path / "index.json")
    service.build_index()
    for line in cases_path.read_text(encoding="utf-8").splitlines():
        case = json.loads(line)
        results = service.search(case["query"], top_k=case["top_k"])
        assert case["expected_source"] in {item["source"] for item in results}


def test_registered_search_uses_business_knowledge() -> None:
    response = search_document(SearchDocumentArgs(query="会员购物积分有效期", top_k=2))
    assert response["ok"] is True
    assert response["data"]["results"][0]["source"] == "member_rules.md"
    assert "数据库安全规范" not in str(response)
