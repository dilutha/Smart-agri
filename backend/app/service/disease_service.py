import uuid

from sqlalchemy.orm import Session
from supabase import Client

from app.core.exceptions import ResourceNotFoundError, ValidationError
from app.ml.inference.disease_predictor import DiseasePredictor
from app.repositories.disease_repository import DiseaseRepository
from app.repositories.farm_repository import FarmRepository

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}
MAX_IMAGE_SIZE_BYTES = 8 * 1024 * 1024  # 8MB


class DiseaseDetectionService:
    def __init__(self, db: Session, predictor: DiseasePredictor, supabase: Client):
        self.db = db
        self.predictor = predictor
        self.supabase = supabase
        self.disease_repo = DiseaseRepository(db)
        self.farm_repo = FarmRepository(db)

    def scan_leaf_image(
        self, farm_id: str, user_id: str, image_bytes: bytes, content_type: str, filename: str
    ) -> dict:
        farm = self.farm_repo.get_by_id_and_owner(farm_id, user_id)
        if farm is None:
            raise ResourceNotFoundError("Farm not found or not owned by this user")

        if content_type not in ALLOWED_CONTENT_TYPES:
            raise ValidationError(f"Unsupported image type: {content_type}")
        if len(image_bytes) > MAX_IMAGE_SIZE_BYTES:
            raise ValidationError("Image exceeds 8MB limit")

        storage_path = f"{user_id}/{farm_id}/{uuid.uuid4()}_{filename}"
        self.supabase.storage.from_("disease-scans").upload(
            storage_path, image_bytes, file_options={"content-type": content_type}
        )
        image_url = self.supabase.storage.from_("disease-scans").get_public_url(storage_path)

        prediction = self.predictor.predict(image_bytes)

        saved = self.disease_repo.create(farm_id=farm_id, image_url=image_url, prediction=prediction)

        return {
            "id": str(saved.id),
            "predicted_disease": prediction["predicted_disease"],
            "confidence": prediction["confidence"],
            "top3_predictions": prediction["top3_predictions"],
            "gradcam_overlay_base64": prediction.get("gradcam_overlay_base64"),
            "image_url": image_url,
            "model_name": prediction["model_name"],
        }