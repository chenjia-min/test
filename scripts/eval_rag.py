"""批量评测RAG检索、拒答和引用。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.rag.service import RAGService


CASES_PATH = (
    ROOT / "evaluations" / "rag_cases.jsonl"
)


def load_cases(path: Path) -> list[dict]:
    """加载JSONL评测数据。"""

    cases = []

    for line_number, line in enumerate(
        path.read_text(
            encoding="utf-8"
        ).splitlines(),
        start=1,
    ):
        if not line.strip():
            continue

        try:
            cases.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"第{line_number}行不是合法JSON：{exc}"
            ) from exc

    return cases


def evaluate() -> bool:
    service = RAGService()
    cases = load_cases(CASES_PATH)

    total = len(cases)
    passed = 0
    refusal_correct = 0
    retrieval_hit = 0
    citation_correct = 0
    answerable_count = 0

    print(f"共加载{total}条RAG测试问题\n")

    for case in cases:
        result = service.retrieve(
            query=case["query"],
            top_k=case.get("top_k", 3),
        )

        expected_answerable = case["answerable"]
        actual_answerable = not result.refused

        # 是否正确回答或拒答
        refusal_ok = (
            expected_answerable
            == actual_answerable
        )

        refusal_correct += int(refusal_ok)

        retrieved_sources = {
            item["source"]
            for item in result.results
        }

        citation_sources = {
            item["source"]
            for item in result.citations
        }

        expected_sources = set(
            case.get("expected_sources", [])
        )

        combined_text = "\n".join(
            item["text"]
            for item in result.results
        )

        expected_terms = case.get(
            "expected_terms",
            [],
        )

        if expected_answerable:
            answerable_count += 1

            source_ok = expected_sources.issubset(
                retrieved_sources
            )

            terms_ok = all(
                term in combined_text
                for term in expected_terms
            )

            citations_ok = (
                bool(citation_sources)
                and citation_sources.issubset(
                    retrieved_sources
                )
            )

            retrieval_hit += int(
                source_ok and terms_ok
            )

            citation_correct += int(
                citations_ok
            )

            case_ok = (
                refusal_ok
                and source_ok
                and terms_ok
                and citations_ok
            )

        else:
            source_ok = True
            terms_ok = True
            citations_ok = (
                result.refused
                and not result.citations
            )

            case_ok = (
                refusal_ok
                and citations_ok
            )

        passed += int(case_ok)

        status = "PASS" if case_ok else "FAIL"

        top_score = (
            result.results[0]["score"]
            if result.results
            else 0.0
        )

        print(
            f"[{status}] {case['id']} "
            f"{case['query']}"
        )
        print(
            f"  预期可回答："
            f"{expected_answerable}"
        )
        print(
            f"  实际拒答：{result.refused}"
        )
        print(
            f"  最高分：{top_score:.4f}"
        )
        print(
            "  检索来源："
            f"{sorted(retrieved_sources)}"
        )

        if not case_ok:
            print(
                f"  拒答判断：{refusal_ok}"
            )
            print(
                f"  来源命中：{source_ok}"
            )
            print(
                f"  关键词命中：{terms_ok}"
            )
            print(
                f"  引用正确：{citations_ok}"
            )

        print()

    pass_rate = (
        passed / total
        if total
        else 0.0
    )

    refusal_accuracy = (
        refusal_correct / total
        if total
        else 0.0
    )

    retrieval_hit_rate = (
        retrieval_hit / answerable_count
        if answerable_count
        else 0.0
    )

    citation_accuracy = (
        citation_correct / answerable_count
        if answerable_count
        else 0.0
    )

    print("=" * 70)
    print(f"总问题数：{total}")
    print(
        f"完全通过：{passed}/{total} "
        f"({pass_rate:.1%})"
    )
    print(
        f"回答/拒答准确率："
        f"{refusal_accuracy:.1%}"
    )
    print(
        f"检索Hit@K："
        f"{retrieval_hit_rate:.1%}"
    )
    print(
        f"引用正确率："
        f"{citation_accuracy:.1%}"
    )

    success = (
        total >= 20
        and pass_rate >= 0.80
        and refusal_accuracy >= 0.80
        and citation_accuracy >= 0.80
    )

    return success


if __name__ == "__main__":
    raise SystemExit(
        0 if evaluate() else 1
    )