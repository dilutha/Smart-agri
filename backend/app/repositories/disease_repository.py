from sqlalchemy.orm import Session

from app.models.prediction import DiseaseScan


class DiseaseRepository:
    def __init__(self, db: Session):
        self.db = db

    def create(self, farm_id: str, image_url: str, prediction: dict) -> DiseaseScan:
        record = DiseaseScan(
            farm_id=farm_id,
            image_url=image_url,
            predicted_disease=prediction["predicted_disease"],
            confidence=prediction["confidence"],
            explanation={"top3_predictions": prediction["top3_predictions"]},
        )
        self.db.add(record)
        self.db.commit()
        self.db.refresh(record)
        return record

    def get_history_for_farm(self, farm_id: str, limit: int = 20) -> list[DiseaseScan]:
        return (
            self.db.query(DiseaseScan)
            .filter(DiseaseScan.farm_id == farm_id)
            .order_by(DiseaseScan.created_at.desc())
            .limit(limit)
            .all()
        )