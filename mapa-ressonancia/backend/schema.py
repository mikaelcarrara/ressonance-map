from pydantic import BaseModel
from typing import List

class ResonateRequest(BaseModel):
    text: str

class ResonanceNode(BaseModel):
    id: str
    similarity: int
    theme: str
    emotion: str
    color: str
    frag: str

class ResonateResponse(BaseModel):
    nodes: List[ResonanceNode]
    count: int
    tone: str
    themes: List[str]
    tags: List[str]

