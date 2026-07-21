from fastapi import APIRouter, Depends, Request
from sqlalchemy.orm import Session

from app.api.v1.deps import get_current_user, get_db
from app.schemas.common_schema import CurrentUser
from app.schemas.crop_schema import CropRecommendationRequest, CropRecommendationResponse
from app.services.crop_service import CropRecommendationService

router = APIRouter(prefix="/crop", tags=["Crop Recommendation"])


@router.post("/recommend", response_model=CropRecommendationResponse, status_code=201)
async def recommend_crop(
    payload: CropRecommendationRequest,
    request: Request,
    user: CurrentUser = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> CropRecommendationResponse:
    """
    Generates a crop recommendation from soil/weather inputs.

    The predictor instance is loaded once at app startup (see main.py's
    lifespan) and reused here — never re-loaded per request.
    """
    predictor = request.app.state.crop_predictor
    service = CropRecommendationService(db, predictor)
    return service.get_recommendation(payload, user_id=user.id)


@router.get("/history/{farm_id}")
async def get_crop_history(
    farm_id: str,
    db: Session = Depends(get_db),
    user: CurrentUser = Depends(get_current_user),
):
    from app.repositories.crop_repository import CropRepository
    from app.repositories.farm_repository import FarmRepository
    from app.core.exceptions import ResourceNotFoundError

    farm = FarmRepository(db).get_by_id_and_owner(farm_id, user.id)
    if farm is None:
        raise ResourceNotFoundError("Farm not found")

    history = CropRepository(db).get_history_for_farm(farm_id)
    return {"farm_id": farm_id, "history": [
        {
            "id": str(h.id), "predicted_crop": h.predicted_crop,
            "confidence": h.confidence, "created_at": h.created_at.isoformat(),
        } for h in history
    ]}