
from uuid import UUID
from pydantic import BaseModel


class BeautifyRequest(BaseModel):
    session_id: UUID  # ou str si tu préfères
    style: str = "nocturne romantique"