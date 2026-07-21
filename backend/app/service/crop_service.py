from sqlalchemy.orm import Session

from app.core.exceptions import ResourceNotFoundError
from app.ml.inference.crop_predictor import CropPredictor
from app.repositories.crop_repository import CropRepository
from app.repositories.farm_repository import FarmRepository
from app.schemas.crop_schema import CropRecommendationRequest, CropRecommendationResponse


class CropRecommendationService:
    def __init__(self, db: Session, predictor: CropPredictor):
        self.db = db
        self.predictor = predictor
        self.crop_repo = CropRepository(db)
        self.farm_repo = FarmRepository(db)

    def get_recommendation(
        self, request: CropRecommendationRequest, user_id: str
    ) -> CropRecommendationResponse:
        farm = self.farm_repo.get_by_id_and_owner(request.farm_id, user_id)
        if farm is None:
            raise ResourceNotFoundError("Farm not found or not owned by this user")

        prediction = self.predictor.predict({
            "nitrogen": request.nitrogen,
            "phosphorus": request.phosphorus,
            "potassium": request.potassium,
            "temperature": request.temperature,
            "humidity": request.humidity,
            "ph": request.ph,
            "rainfall": request.rainfall,
        })

        explanation_text = self._build_explanation(prediction, request)

        saved = self.crop_repo.create(
            farm_id=request.farm_id,
            inputs=request.model_dump(exclude={"farm_id"}),
            prediction=prediction,
        )

        return CropRecommendationResponse(
            id=str(saved.id),
            predicted_crop=prediction["predicted_crop"],
            confidence=prediction["confidence"],
            feature_importance=prediction["feature_importance"],
            model_name=prediction["model_name"],
            explanation_text=explanation_text,
        )

    @staticmethod
    def _build_explanation(prediction: dict, request: CropRecommendationRequest) -> str:
        """
        Converts raw feature importance into a human-readable sentence.
        This is deliberately simple, rule-templated text — the Recommendation
        Engine (Module 6) later combines this with Knowledge Graph and
        Expert Rule explanations into the final unified explanation.
        """
        top_feature = max(prediction["feature_importance"], key=prediction["feature_importance"].get)
        readable_names = {
            "N": "nitrogen level", "P": "phosphorus level", "K": "potassium level",
            "temperature": "temperature", "humidity": "humidity",
            "ph": "soil pH", "rainfall": "rainfall",
        }
        return (
            f"{prediction['predicted_crop'].title()} is recommended with "
            f"{prediction['confidence']:.1%} confidence. The most influential "
            f"factor was {readable_names.get(top_feature, top_feature)}."
        )