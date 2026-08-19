from typing import Any

from app.rag.service import RAGService
from app.schemas.tools import SearchDocumentArgs


SEARCH_DOCUMENT_TOOL = {
    "type": "function",
    "function": {
        "name": "search_document",
        "description": (
            "搜索订单、退款、会员和销售数据字典，"
            "返回相关业务知识、引用来源和拒答判断。"
        ),
        "parameters": SearchDocumentArgs.model_json_schema(),
    },
}


def search_document(
    args: SearchDocumentArgs,
) -> dict[str, Any]:
    try:
        service = RAGService()

        retrieval = service.retrieve(
            query=args.query,
            top_k=args.top_k,
        )

    except (
        OSError,
        ValueError,
        KeyError,
        RuntimeError,
    ) as exc:
        return {
            "ok": False,
            "error": {
                "code": "RAG_SEARCH_ERROR",
                "message": f"业务知识检索失败：{exc}",
            },
        }

    return {
        "ok": True,
        "data": retrieval.to_dict(),
    }


if __name__ == "__main__":
    import json

    test_questions = [
        "未发货订单退款审核时间",
        "北京明天天气怎么样",
    ]

    for question in test_questions:
        args = SearchDocumentArgs(
            query=question,
            top_k=3,
        )

        result = search_document(args)

        print(
            json.dumps(
                result,
                ensure_ascii=False,
                indent=2,
            )
        )