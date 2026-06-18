# Fruit Fly Detection

A clean local Flask web app for fruit fly species and sex detection. Upload an image in the browser, run the bundled YOLO26 model, and view annotated results plus species-level Female and Male counts.

![Project overview](assets/project-overview.png)

## Project Structure

```text
fruit_fly_detection_release/
  app.py
  video_processor.py
  requirements.txt
  .env.example
  .gitignore
  README.md
  assets/
    project-overview.png
  models/
    yolo-fly.pt
  templates/
    index.html
  ultralytics/
    ...
```

The `ultralytics/` directory is included intentionally. The bundled `models/yolo-fly.pt` checkpoint depends on custom `ultralytics.nn.extra_modules`, so the standard PyPI `ultralytics` package cannot load it by itself.

## Requirements

- Python 3.9 to 3.11 is recommended.
- CPU works for local testing. CUDA-enabled PyTorch can be used for faster inference if your machine supports it.

## Quick Start

1. Create and activate a virtual environment.

```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

2. Install dependencies.

```powershell
pip install -r requirements.txt
```

3. Create local environment settings.

```powershell
copy .env.example .env
```

4. Start the web app.

```powershell
python app.py
```

5. Open the browser.

```text
http://127.0.0.1:5000
```

## Configuration

The app reads optional settings from environment variables or `.env` if you load it yourself in your shell.

| Variable | Default | Description |
| --- | --- | --- |
| `FLASK_SECRET_KEY` | `dev-only-change-me` | Local Flask secret. Change this for any shared deployment. |
| `MODEL_PATH` | `models/yolo-fly.pt` | Path to the fruit fly detection model. |
| `MAX_UPLOAD_MB` | `10` | Maximum upload size in MB. |
| `FLASK_HOST` | `127.0.0.1` | Host used by `python app.py`. |
| `FLASK_PORT` | `5000` | Port used by `python app.py`. |
| `FLASK_DEBUG` | `0` | Set to `1` only during local debugging. |

## Detection Labels

Class labels should use this format:

```text
LatinName_gender
```

Examples:

```text
B.dorsalis_female
B.dorsalis_male
B.cucuribitae_female
```

The app splits labels at the last underscore. For `B.dorsalis_female`, the species is `B.dorsalis` and the sex is `Female`.

## API

### `GET /`

Renders the single Fruit Fly Detection web page.

### `POST /detect_image_local`

Uploads one image file using form field `image`.

Supported formats:

- JPG
- JPEG
- PNG
- WEBP

Response fields:

- `success`
- `has_detections`
- `detection_count`
- `species_sex_counts`
- `species_total_counts`
- `summary_lines`
- `average_confidence`
- `detections`
- `annotated_image`

## GitHub Hygiene

This release excludes local secrets, databases, logs, virtual environments, MQTT code, camera code, old management pages, and extra model weights. Keep `.env` private and commit `.env.example` only.
