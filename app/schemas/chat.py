from pydantic import BaseModel, Field

# BaseModel：用来建立数据模型
# Field：用来规定数据要求


class ChatRequest(BaseModel):
    message: str = Field(
        min_length=1,
        max_length=4000,
        description="用户输入的问题",
    )


class HealthResponse(BaseModel):
    status: str
