from fastapi import APIRouter, Depends

from app.api.v1.deps import get_current_user
from app.schemas.common_schema import CurrentUser

router = APIRouter(prefix="/auth", tags=["Auth"])


@router.get("/me", response_model=CurrentUser)
async def read_current_user(user: CurrentUser = Depends(get_current_user)) -> CurrentUser:
    """Returns the authenticated user's profile. Proves the JWT dependency works end-to-end."""
    return user