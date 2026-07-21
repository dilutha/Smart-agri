from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.user import Profile


class UserRepository:
    def __init__(self, db: Session):
        self.db = db

    def get_by_id(self, user_id: str) -> Profile | None:
        stmt = select(Profile).where(Profile.id == user_id)
        return self.db.execute(stmt).scalar_one_or_none()

    def create_profile(self, user_id: str, email: str, full_name: str | None) -> Profile:
        profile = Profile(id=user_id, email=email, full_name=full_name, role="farmer")
        self.db.add(profile)
        self.db.commit()
        self.db.refresh(profile)
        return profile