import base64
import tempfile
from pathlib import Path
from typing import Any, Dict

import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from insurance_ocr_pipeline import InsuranceDocumentExtractor

app = FastAPI(title="MedExtract API", version="1.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).parent
STATIC_DIR = BASE_DIR / "static"
STATIC_DIR.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Initialize OCR pipeline once at startup
extractor = InsuranceDocumentExtractor()

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
MAX_FILE_SIZE_BYTES = 15 * 1024 * 1024  # 15 MB


def encode_image_file_to_data_url(image_path: str) -> str:
    img = cv2.imread(image_path)
    if img is None:
        return ""
    success, buffer = cv2.imencode(".png", img)
    if not success:
        return ""
    b64 = base64.b64encode(buffer.tobytes()).decode("utf-8")
    return f"data:image/png;base64,{b64}"


@app.get("/")
async def serve_ui() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI file static/index.html not found.")
    return FileResponse(str(index_path))


@app.get("/api/health")
async def health_check() -> Dict[str, Any]:
    return {
        "status": "online",
        "engine": "PaddleOCR + SpatialKV",
        "checkpoint_loaded": False,
        "weights_path": None,
    }


@app.post("/api/extract")
async def extract_document(file: UploadFile = File(...)) -> JSONResponse:
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: JPG, PNG, TIFF.",
        )

    contents = await file.read()
    if len(contents) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 15MB limit.")

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        input_path = tmp_path / f"input{ext}"
        vis_path = tmp_path / "annotated.png"

        input_path.write_bytes(contents)

        try:
            extraction = extractor.extract(str(input_path), vis_output_path=str(vis_path))
            extraction["source_file"] = file.filename or extraction["source_file"]
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Extraction failed: {exc}") from exc

        original_b64 = encode_image_file_to_data_url(str(input_path))
        annotated_b64 = encode_image_file_to_data_url(str(vis_path))

        return JSONResponse(
            content={
                "extraction": extraction,
                "images": {
                    "original": original_b64,
                    "annotated": annotated_b64,
                },
            }
        )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)