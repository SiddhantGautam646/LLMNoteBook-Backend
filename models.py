from pydantic import BaseModel
from typing import List, Literal
from datetime import datetime

class PDFMetadata(BaseModel):
    filename: str

class AskRequest(BaseModel):
    pdf_id: str
    question: str

class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    text: str
    created_at: datetime

class ChatHistoryResponse(BaseModel):
    pdf_id: str
    messages: List[ChatMessage]
