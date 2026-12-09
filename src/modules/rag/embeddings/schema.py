from pydantic import BaseModel
from modules.rag.chunkings.schema import DocumentChunk

class EmbeddedChunk(BaseModel):
    chunk: DocumentChunk
    vectors: list[float]
