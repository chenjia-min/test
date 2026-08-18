from typing import Any

from app.rag.service import RAGService
from app.schemas.tools import SearchDocumentArgs

SEARCH_DOCUMENT_TOOL = {
    "type": "function",
    "function": {
        "name": "search_document",
        "description": ("搜索订单、退款、会员和销售数据字典，返回最相关的业务知识片段。"),
        "parameters": SearchDocumentArgs.model_json_schema(),
    },
}


def search_document(
    args: SearchDocumentArgs,
) -> dict[str, Any]:
    try:
        results = RAGService().search(args.query, top_k=args.top_k)
    except (OSError, ValueError, KeyError) as exc:
        return {
            "ok": False,
            "error": {
                "code": "RAG_SEARCH_ERROR",
                "message": f"业务知识检索失败：{exc}",
            },
        }

    return {
        "ok": True,
        "data": {
            "query": args.query,
            "result_count": len(results),
            "results": results,
        },
    }


if __name__ == "__main__":
    raw_arguments = {
        "query": "未发货订单退款审核时间",
        "top_k": 2,
    }

    args = SearchDocumentArgs.model_validate(raw_arguments)
    result = search_document(args)

    import json

    print(json.dumps(result, ensure_ascii=False, indent=2))
