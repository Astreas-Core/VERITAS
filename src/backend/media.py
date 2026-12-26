from fastapi import APIRouter, UploadFile, File, HTTPException
from pathlib import Path
import uuid

router = APIRouter()

UPLOAD_DIR = Path("dataset/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_TYPES = {
    "image/jpeg",
    "image/png",
    "image/webp",
    "video/mp4",
    "video/quicktime"
}

@router.post("/upload")
async def upload_media(file: UploadFile = File(...)):

    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(
            status_code=400,
            detail="Unsupported media format."
        )

    extension = Path(file.filename).suffix.lower()
    filename = f"{uuid.uuid4()}{extension}"

    file_path = UPLOAD_DIR / filename

    content = await file.read()

    if not content:
        raise HTTPException(status_code=400, detail="Empty file.")

    if len(content) > 100 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File exceeds 100 MB.")

    file_path.write_bytes(content)

    return {
        "message": "Media uploaded successfully",
        "filename": filename,
        "media_type": file.content_type,
        "size_bytes": len(content)
    }