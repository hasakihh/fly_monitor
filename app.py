import os
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

from video_processor import VideoProcessor


BASE_DIR = Path(__file__).resolve().parent


def load_dotenv_file():
    env_path = BASE_DIR / ".env"
    if not env_path.exists():
        return

    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_dotenv_file()

def resolve_app_path(value):
    path = Path(value)
    return path if path.is_absolute() else BASE_DIR / path


MODEL_PATH = resolve_app_path(os.getenv("MODEL_PATH", "models/yolo-fly.pt"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "10"))
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
app.secret_key = os.getenv("FLASK_SECRET_KEY", "dev-only-change-me")

processor = VideoProcessor(MODEL_PATH)


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route("/")
def index():
    return render_template("index.html", max_upload_mb=MAX_UPLOAD_MB)


@app.route("/detect_image_local", methods=["POST"])
def detect_image_local():
    if "image" not in request.files:
        return jsonify({"success": False, "message": "Please upload an image."}), 400

    file = request.files["image"]
    filename = secure_filename(file.filename or "")
    if not filename or not allowed_file(filename):
        return jsonify({
            "success": False,
            "message": "Only JPG, PNG, and WEBP images are supported."
        }), 400

    image_bytes = file.read()
    if not image_bytes:
        return jsonify({"success": False, "message": "The uploaded file is empty."}), 400

    image_array = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(image_array, cv2.IMREAD_COLOR)
    if image is None:
        return jsonify({"success": False, "message": "Unable to read the uploaded image."}), 400

    try:
        result = processor.detect_image(image)
        return jsonify({"success": True, **result})
    except Exception as exc:
        app.logger.exception("Detection failed")
        return jsonify({"success": False, "message": f"Detection failed: {exc}"}), 500


@app.errorhandler(413)
def file_too_large(_error):
    return jsonify({
        "success": False,
        "message": f"Image is too large. Maximum upload size is {MAX_UPLOAD_MB} MB."
    }), 413


if __name__ == "__main__":
    host = os.getenv("FLASK_HOST", "127.0.0.1")
    port = int(os.getenv("FLASK_PORT", "5000"))
    debug = os.getenv("FLASK_DEBUG", "0") == "1"
    app.run(host=host, port=port, debug=debug)
