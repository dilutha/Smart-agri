
from sqlalchemy import Column, String
from sqlalchemy.dialects.postgresql import UUID

from app.models.base import Base, TimestampMixin


class Profile(Base, TimestampMixin):
    __tablename__ = "profiles"

    id = Column(UUID(as_uuid=True), primary_key=True)  # matches auth.users.id
    email = Column(String, nullable=False, unique=True)
    full_name = Column(String, nullable=True)
    role = Column(String, nullable=False, default="farmer")  # "farmer" | "admin"