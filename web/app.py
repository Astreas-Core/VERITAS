import base64
import hashlib
import ipaddress
import os
import shutil
import socket
import sys
import tempfile
from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from flask import Flask, jsonify, render_template, request
from PIL import ExifTags, Image, UnidentifiedImageError

from src.ai.inference import VeritasInference
from src.ai.video_inference import VeritasVideoInference


app = Flask(
    __name__,
    template_folder="templates",
    static_folder="static",
)

# Maximum image size: 10 MB; maximum video upload size: 50 MB
MAX_BYTES = 10 * 1024 * 1024
MAX_VIDEO_BYTES = 50 * 1024 * 1024
app.config["MAX_CONTENT_LENGTH"] = MAX_VIDEO_BYTES

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}
ALLOWED_VIDEO_EXTENSIONS = {"mp4", "mov", "webm", "avi"}

inference_service = None
video_service = None


def get_inference_service():
    global inference_service
    if inference_service is None:
        inference_service = VeritasInference()
    return inference_service


def get_video_service():
    global video_service
    if video_service is None:
        video_service = VeritasVideoInference(get_inference_service())
    return video_service


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def _detect_provenance(image_bytes: bytes, exif_map: dict, png_info: dict) -> dict:
    """Inspect embedded XMP, IPTC, EXIF, and C2PA/JUMBF provenance markers."""
    signals = []

    # Decode printable ASCII/UTF-8 snippets from XMP/C2PA headers (first 256 KB)
    head_text = image_bytes[:262144].decode("latin-1", errors="ignore")
    combined_meta = " ".join(
        [head_text]
        + [f"{k}:{v}" for k, v in exif_map.items()]
        + [f"{k}:{v}" for k, v in (png_info or {}).items() if isinstance(v, str)]
    )
    lower_meta = combined_meta.lower()

    google_markers = [
        ("Made with Google AI", "made with google ai"),
        ("Google AI / Imagen / Gemini", "google ai"),
        ("Google Generative / Magic Editor", "compositewithtrainedalgorithmicmedia"),
        ("IPTC Trained Algorithmic Media", "trainedalgorithmicmedia"),
        ("Google CreatorTool", "creatortool=\"google"),
    ]
    for label, needle in google_markers:
        if needle in lower_meta:
            signals.append(label)

    has_c2pa = ("c2pa" in lower_meta) or (b"jumb" in image_bytes[:262144])
    if has_c2pa:
        signals.append("C2PA / JUMBF Content Credentials")

    other_ai = [
        ("OpenAI / DALL-E", "openai"),
        ("Midjourney", "midjourney"),
        ("Stable Diffusion / ComfyUI", "stable diffusion"),
        ("Adobe Firefly", "firefly"),
    ]
    for label, needle in other_ai:
        if needle in lower_meta:
            signals.append(label)

    if any("Google" in s for s in signals):
        status = "GOOGLE_AI_METADATA"
        summary = "Google AI / Gemini / Edited Metadata Detected"
    elif any("OpenAI" in s for s in signals):
        status = "AI_PROVENANCE_CONFIRMED"
        summary = "OpenAI / ChatGPT AI Provenance Detected"
    elif any("IPTC" in s for s in signals) or any(
        k in s for s in signals for k in ("Midjourney", "Stable Diffusion", "Firefly")
    ):
        status = "AI_PROVENANCE_CONFIRMED"
        summary = "AI Generation Provenance Detected (IPTC / Metadata)"
    elif has_c2pa:
        status = "C2PA_PRESENT"
        summary = "C2PA / JUMBF Content Credentials Present"
    else:
        status = "NONE"
        summary = "No Google AI / C2PA Metadata Found"

    return {
        "status": status,
        "summary": summary,
        "signals": signals,
        "synthid_note": (
            "Pixel-level Google SynthID watermarks are proprietary and cannot be decoded offline; "
            "this check inspects embedded IPTC/XMP/C2PA provenance tags."
        ),
    }


def _extract_metadata(image: Image.Image, image_bytes: bytes) -> dict:
    """Extract forensic EXIF, PNG text chunks, provenance, dimensions, and SHA-256 hash."""
    exif_raw = image.getexif()
    exif_map = {}
    if exif_raw:
        for tag_id, val in exif_raw.items():
            name = ExifTags.TAGS.get(tag_id, str(tag_id))
            if isinstance(val, bytes):
                continue
            exif_map[name] = str(val)[:120]

    png_keys = [
        k for k in (image.info or {}).keys()
        if k.lower() in {"parameters", "prompt", "workflow", "software", "comment", "description"}
    ]

    return {
        "format": image.format or "UNKNOWN",
        "width": image.width,
        "height": image.height,
        "mode": image.mode,
        "size_kb": round(len(image_bytes) / 1024, 1),
        "sha256_short": hashlib.sha256(image_bytes).hexdigest()[:16],
        "exif_present": bool(exif_raw),
        "camera_make": exif_map.get("Make"),
        "camera_model": exif_map.get("Model"),
        "software": exif_map.get("Software"),
        "datetime": exif_map.get("DateTimeOriginal") or exif_map.get("DateTime"),
        "png_ai_tags": png_keys,
        "provenance": _detect_provenance(image_bytes, exif_map, image.info or {}),
    }


def _analyze_bytes(image_bytes: bytes, include_data_url: bool = False) -> dict:
    """Validate, extract metadata, and run ensemble inference on raw image bytes."""
    probe = Image.open(BytesIO(image_bytes))
    probe.verify()

    image = Image.open(BytesIO(image_bytes))
    image.load()
    metadata = _extract_metadata(image, image_bytes)

    rgb = image.convert("RGB")
    service = get_inference_service()
    result = service.predict(rgb, include_heatmap=True)

    prov_status = metadata["provenance"]["status"]
    if prov_status in {"GOOGLE_AI_METADATA", "AI_PROVENANCE_CONFIRMED"}:
        result["visual_prediction"] = result["prediction"]
        result["visual_ai_probability"] = result["ai_probability"]
        result["prediction"] = "AI_GENERATED"
        result["provenance_override"] = True
        result["ai_probability"] = max(result["ai_probability"], 99.0)
        result["real_probability"] = round(100.0 - result["ai_probability"], 2)
    else:
        result["provenance_override"] = False

    payload = {
        "success": True,
        **result,
        "metadata": metadata,
        "message": (
            "This result is an AI-based estimate, "
            "not definitive proof of image authenticity."
        ),
    }

    if include_data_url:
        buf = BytesIO()
        rgb.save(buf, format="JPEG", quality=92)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        payload["image_data_url"] = f"data:image/jpeg;base64,{b64}"

    return payload


def _is_safe_public_url(raw_url: str) -> tuple[bool, str]:
    """Validate URL scheme and block private/loopback IP targets."""
    parsed = urlparse(raw_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False, "Please provide a valid http:// or https:// image URL."

    try:
        ip_str = socket.gethostbyname(parsed.hostname)
        ip_obj = ipaddress.ip_address(ip_str)
        if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local or ip_obj.is_reserved:
            return False, "Local or private network URLs are not allowed."
    except OSError:
        return False, "Could not resolve the image URL hostname."

    return True, ""


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/analyze", methods=["POST"])
def analyze_image():
    if "image" not in request.files:
        return jsonify({"success": False, "error": "No image was uploaded."}), 400

    uploaded_file = request.files["image"]
    if not uploaded_file.filename:
        return jsonify({"success": False, "error": "Please select an image."}), 400

    if not allowed_file(uploaded_file.filename):
        return jsonify({
            "success": False,
            "error": "Only JPG, PNG and WEBP images are supported.",
        }), 400

    try:
        image_bytes = uploaded_file.read()
        if not image_bytes:
            return jsonify({"success": False, "error": "The uploaded file is empty."}), 400

        return jsonify(_analyze_bytes(image_bytes, include_data_url=False))

    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        return jsonify({
            "success": False,
            "error": "The uploaded file is not a valid supported image.",
        }), 400

    except Exception:
        app.logger.exception("Image analysis failed.")
        return jsonify({
            "success": False,
            "error": "Image analysis failed. Please try again.",
        }), 500


@app.route("/api/analyze-url", methods=["POST"])
def analyze_image_url():
    data = request.get_json(silent=True) or {}
    raw_url = (data.get("url") or "").strip()

    ok, err_msg = _is_safe_public_url(raw_url)
    if not ok:
        return jsonify({"success": False, "error": err_msg}), 400

    try:
        req = Request(
            raw_url,
            headers={"User-Agent": "Mozilla/5.0 (VERITAS Forensics Scanner)"},
        )
        with urlopen(req, timeout=10) as resp:
            image_bytes = resp.read(MAX_BYTES + 1)

        if not image_bytes:
            return jsonify({"success": False, "error": "Downloaded image is empty."}), 400
        if len(image_bytes) > MAX_BYTES:
            return jsonify({"success": False, "error": "Remote image exceeds 10 MB."}), 413

        return jsonify(_analyze_bytes(image_bytes, include_data_url=True))

    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        return jsonify({
            "success": False,
            "error": "The URL did not return a valid JPG, PNG, or WEBP image.",
        }), 400

    except Exception:
        app.logger.exception("URL image analysis failed.")
        return jsonify({
            "success": False,
            "error": "Could not fetch or analyze the image URL.",
        }), 500


@app.route("/api/analyze-video", methods=["POST"])
def analyze_video():
    if "video" not in request.files:
        return jsonify({"success": False, "error": "No video file was uploaded."}), 400

    uploaded = request.files["video"]
    if not uploaded.filename:
        return jsonify({"success": False, "error": "Please select a video file."}), 400

    ext = Path(uploaded.filename).suffix.lower().lstrip(".")
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        return jsonify({
            "success": False,
            "error": "Only MP4, MOV, WEBM, and AVI videos are supported.",
        }), 400

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}") as tmp:
            tmp_path = tmp.name
            uploaded.save(tmp_path)

        result = get_video_service().analyze_video(tmp_path, num_frames=12)
        return jsonify({"success": True, **result})
    except ValueError as err:
        return jsonify({"success": False, "error": str(err)}), 400
    except Exception:
        app.logger.exception("Video analysis failed.")
        return jsonify({"success": False, "error": "Video analysis failed."}), 500
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


@app.route("/api/analyze-reel", methods=["POST"])
def analyze_reel():
    data = request.get_json(silent=True) or {}
    raw_url = (data.get("url") or "").strip()

    ok, err_msg = _is_safe_public_url(raw_url)
    if not ok:
        return jsonify({"success": False, "error": err_msg}), 400

    tmp_dir = tempfile.mkdtemp(prefix="veritas_reel_")
    try:
        import yt_dlp

        ydl_opts = {
            "outtmpl": os.path.join(tmp_dir, "reel.%(ext)s"),
            "format": "best[ext=mp4][filesize<50M]/best[ext=mp4]/best",
            "max_filesize": MAX_VIDEO_BYTES,
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "socket_timeout": 15,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(raw_url, download=True)
            downloaded = Path(ydl.prepare_filename(info))
            if not downloaded.exists():
                candidates = list(Path(tmp_dir).glob("reel.*"))
                if not candidates:
                    return jsonify({
                        "success": False,
                        "error": "Could not download video from this URL.",
                    }), 400
                downloaded = candidates[0]

        result = get_video_service().analyze_video(downloaded, num_frames=12)
        reel_meta = {
            "title": (info.get("title") or "Social Media Reel")[:120],
            "uploader": info.get("uploader") or info.get("channel") or "Unknown",
            "platform": info.get("extractor_key") or "Social",
        }
        return jsonify({"success": True, "reel_meta": reel_meta, **result})
    except ValueError as err:
        return jsonify({"success": False, "error": str(err)}), 400
    except Exception as exc:
        app.logger.warning("Reel download/analysis failed: %s", exc)
        return jsonify({
            "success": False,
            "error": "Could not fetch reel (it may be private, login-gated, or unsupported).",
        }), 400
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


@app.errorhandler(413)
def file_too_large(_error):
    return jsonify({
        "success": False,
        "error": "Uploaded media exceeds size limit (10 MB images / 50 MB videos).",
    }), 413


if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("VERITAS DIGITAL TRUST PLATFORM")
    print("Starting development server...")
    print("=" * 50)
    app.run(host="127.0.0.1", port=5000, debug=False)
