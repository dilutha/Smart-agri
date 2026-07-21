from collections.abc import Generator

from fastapi import Depends, Header
from sqlalchemy.orm import Session

from app.core.exceptions import AuthenticationError
from app.core.security import TokenPayload, decode_supabase_jwt
from app.db.session import SessionLocal
from app.repositories.user_repository import UserRepository
from app.schemas.common_schema import CurrentUser


def get_db() -> Generator[Session, None, None]:
    """
    Yields a DB session per-request, always closed afterward.

    Why a generator: FastAPI's Depends() calls this, runs the route with
    the yielded session, then resumes here to close it — guaranteeing
    the connection is released even if the route raises an exception.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _extract_bearer_token(authorization: str | None = Header(default=None)) -> str:
    if not authorization or not authorization.startswith("Bearer "):
        raise AuthenticationError("Missing or malformed Authorization header")
    return authorization.removeprefix("Bearer ").strip()


def get_current_user(
    token: str = Depends(_extract_bearer_token),
    db: Session = Depends(get_db),
) -> CurrentUser:
    """
    Verifies the JWT and loads the user's profile (including role).

    This is THE security boundary of the application. Any route that
    depends on this is guaranteed to run only for a verified, existing user.
    """
    payload: TokenPayload = decode_supabase_jwt(token)

    user_repo = UserRepository(db)
    profile = user_repo.get_by_id(payload.sub)

    if profile is None:
        raise AuthenticationError("User profile not found")

    return CurrentUser(
        id=profile.id,
        email=payload.email,
        role=profile.role,
        full_name=profile.full_name,
    )


def require_admin(user: CurrentUser = Depends(get_current_user)) -> CurrentUser:
    """
    Stricter dependency for admin-only routes.

    Why a separate dependency rather than an `if` check inside each route:
    keeps authorization declarative — visible in the route signature itself,
    e.g. `Depends(require_admin)` — rather than buried in function bodies.
    """
    if user.role != "admin":
        raise AuthenticationError("Admin privileges required")
    return user