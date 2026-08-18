from pydantic import BaseModel, Field


class GetSchemaArgs(BaseModel):
    table_name: str | None = Field(
        default=None,
        max_length=100,
    )


class ExecuteSqlArgs(BaseModel):
    sql: str = Field(
        min_length=1,
        max_length=2000,
    )


class SearchDocumentArgs(BaseModel):
    query: str = Field(
        min_length=1,
        max_length=500,
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=5,
    )
