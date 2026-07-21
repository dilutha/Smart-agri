
from pydantic import BaseModel


class CurrentUser(BaseModel):
    id: str
    email: str | None
    role: str
    full_name: str | None = None