import hashlib
from fastapi import APIRouter, HTTPException
from pathlib import Path
from PIL import Image, UnidentifiedImageError

router = APIRouter()

UPLOAD_DIR = Path("dataset/uploads").resolve()


@router.get("/image/{filename}")
def inspect_image(filename: str):

    # Prevent directory traversal
    if Path(filename).name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename")

    file_path = (UPLOAD_DIR / filename).resolve()

    if file_path.parent != UPLOAD_DIR:
        raise HTTPException(status_code=400, detail="Invalid file path")

    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Image not found")

    file_hash = hashlib.sha256(file_path.read_bytes()).hexdigest()

    try:
        with Image.open(file_path) as image:

            return {
                "filename": filename,
                "format": image.format,
                "width": image.width,
                "height": image.height,
                "color_mode": image.mode,
                "size_bytes": file_path.stat().st_size,
                "exif_present": bool(image.getexif()),
                "sha256": file_hash,
            }

    except (UnidentifiedImageError, OSError):
        raise HTTPException(
            status_code=400,
            detail="Unable to inspect this image"
        )