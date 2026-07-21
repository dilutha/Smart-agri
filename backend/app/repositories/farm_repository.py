from sqlalchemy.orm import Session

from app.models.farm import Farm


class FarmRepository:
    def __init__(self, db: Session):
        self.db = db

    def get_by_id_and_owner(self, farm_id: str, owner_id: str) -> Farm | None:
        return (
            self.db.query(Farm)
            .filter(Farm.id == farm_id, Farm.owner_id == owner_id)
            .first()
        )