from sqlalchemy.orm import Session

from app.models.prediction import CropRecommendation


class CropRepository:
    def __init__(self, db: Session):
        self.db = db

    def create(self, farm_id: str, inputs: dict, prediction: dict) -> CropRecommendation:
        record = CropRecommendation(
            farm_id=farm_id,
            nitrogen=inputs["nitrogen"],
            phosphorus=inputs["phosphorus"],
            potassium=inputs["potassium"],
            temperature=inputs["temperature"],
            humidity=inputs["humidity"],
            ph=inputs["ph"],
            rainfall=inputs["rainfall"],
            predicted_crop=prediction["predicted_crop"],
            confidence=prediction["confidence"],
            feature_importance=prediction["feature_importance"],
        )
        self.db.add(record)
        self.db.commit()
        self.db.refresh(record)
        return record

    def get_history_for_farm(self, farm_id: str, limit: int = 20) -> list[CropRecommendation]:
        return (
            self.db.query(CropRecommendation)
            .filter(CropRecommendation.farm_id == farm_id)
            .order_by(CropRecommendation.created_at.desc())
            .limit(limit)
            .all()
        )