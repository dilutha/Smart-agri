from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from sqlalchemy.orm import Session

from app.api.v1.deps import get_current_user, get_db
from app.schemas.common_schema import CurrentUser
from app.services.disease_service import DiseaseDetectionService

router = APIRouter(prefix="/disease", tags=["Disease Detection"])


@router.post("/scan", status_code=201)
async def scan_leaf(
    request: Request,
    farm_id: str = Form(...),
    file: UploadFile = File(...),
    user: CurrentUser = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    image_bytes = await file.read()

    predictor = request.app.state.disease_predictor
    supabase_client = request.app.state.supabase_client

    service = DiseaseDetectionService(db, predictor, supabase_client)
    return service.scan_leaf_image(
        farm_id=farm_id,
        user_id=user.id,
        image_bytes=image_bytes,
        content_type=file.content_type,
        filename=file.filename,
    )