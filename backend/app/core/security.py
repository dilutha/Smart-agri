from datetime import datetime, timezone

from jose import JWTError, jwt
from pydantic import BaseModel

from app.core.config import get_settings
from app.core.exceptions import AuthenticationError

settings = get_settings()

ALGORITHM = "HS256"


class TokenPayload(BaseModel):
    sub: str          # Supabase user id (uuid)
    email: str | None = None
    role: str | None = None
    exp: int


def decode_supabase_jwt(token: str) -> TokenPayload:
    """
    Decode and validate a Supabase access token.

    Raises AuthenticationError if the token is malformed, expired,
    or has an invalid signature.
    """
    try:
        payload = jwt.decode(
            token,
            settings.SUPABASE_JWT_SECRET,
            algorithms=[ALGORITHM],
            audience="authenticated",
        )
    except JWTError as exc:
        raise AuthenticationError(f"Invalid authentication token: {exc}") from exc

    token_data = TokenPayload(**payload)

    if datetime.fromtimestamp(token_data.exp, tz=timezone.utc) < datetime.now(timezone.utc):
        raise AuthenticationError("Token has expired")

    return token_data