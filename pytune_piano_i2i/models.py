from typing import Optional
from uuid import UUID
from pydantic import BaseModel, EmailStr

class BeautifyRequest(BaseModel):
    session_id: UUID
    style: str = "nocturne romantique"

    # 🎯 Destinataire (optionnel)
    recipient_email: Optional[EmailStr] = None
    recipient_name: Optional[str] = None

    # ✉️ Template email (optionnel)
    email_template_name: str = "piano_beautify_email.html"