"""Evaluate whether expected sources and keywords are retrieved."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.rag.service import RAGService


def evaluate(cases_path: Path) -> bool:
    service = RAGService()
    cases = [json.loads(line) for line in cases_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    passed = 0
    for case in cases:
        results = service.search(case["query"], top_k=case.get("top_k", 3))
        sources = {item["source"] for item in results}
        combined = "\n".join(item["text"] for item in results)
        source_ok = case["expected_source"] in sources
        terms_ok = all(term in combined for term in case.get("expected_terms", []))
        ok = source_ok and terms_ok
        passed += int(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {case['query']} -> {', '.join(sources)}")
    print(f"score: {passed}/{len(cases)} ({passed / len(cases):.0%})")
    return passed == len(cases)


if __name__ == "__main__":
    raise SystemExit(0 if evaluate(ROOT / "evaluations" / "rag_cases.jsonl") else 1)
