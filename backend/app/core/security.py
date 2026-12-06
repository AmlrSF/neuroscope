import hmac
from fastapi import Depends, Header, HTTPException, UploadFile, status
from app.core.config import Settings, get_settings

def require_api_key(x_api_key: str = Header(default=""), s: Settings = Depends(get_settings)) -> None:
    """Protects privileged endpoints (reload, later: training). Send header X-API-Key."""
    if not s.api_key or not hmac.compare_digest(x_api_key, s.api_key):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing or invalid API key.")

ALLOWED_TYPES = {"image/jpeg", "image/png"}
MIN_SIDE, MAX_SIDE = 32, 4096

async def read_validated_image(file: UploadFile, max_mb: int) -> bytes:
    """Read an upload with size/type/dimension checks. Never trusts the filename or content-type alone."""
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(415, "Only JPEG or PNG images are accepted.")
    data = await file.read(max_mb * 1024 * 1024 + 1)
    if len(data) > max_mb * 1024 * 1024:
        raise HTTPException(413, f"File too large (limit {max_mb} MB).")
    if not data:
        raise HTTPException(400, "Empty file.")
    import io
    from PIL import Image, UnidentifiedImageError
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
        with Image.open(io.BytesIO(data)) as im:
            fmt, (w, h) = im.format, im.size
    except (UnidentifiedImageError, OSError, SyntaxError):
        raise HTTPException(400, "File is not a valid image.")
    if fmt not in ("JPEG", "PNG"):
        raise HTTPException(415, "Only JPEG or PNG images are accepted.")
    if min(w, h) < MIN_SIDE or max(w, h) > MAX_SIDE:
        raise HTTPException(400, f"Image dimensions must be between {MIN_SIDE} and {MAX_SIDE}px per side.")
    return data
