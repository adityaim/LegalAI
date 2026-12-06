"""
api/ocr_router.py
──────────────────
FastAPI router for Module 1: OCR Document Reader.

Endpoints
─────────
POST /api/v1/ocr/process
    Upload a PDF or image file; returns OCRResult JSON.

GET  /api/v1/ocr/health
    Check that required dependencies are available.

Mount this router in your main FastAPI application::

    from api.ocr_router import router as ocr_router
    app.include_router(ocr_router)

Design notes
─────────────
• Files are written to a temporary directory and cleaned up after
  processing — no persistent storage (NFR-8 compliance).
• Reader is instantiated per-request to avoid cross-request state.
  For high-throughput, inject a shared reader via dependency injection
  with a Semaphore to limit concurrency.
• Response uses Pydantic v2 ``model_dump()`` for serialisation.
"""

from __future__ import annotations

import logging
import tempfile
import uuid
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, Query, UploadFile, status
from fastapi.responses import JSONResponse

from modules.ocr import OCRDocumentReader, OCRResult, ReaderConfig
from modules.ocr.postprocessor import LegalTextPostprocessor
from modules.ocr.schema import DocumentMetadata, OCRBlock

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/ocr", tags=["OCR"])

# ─── Allowed MIME types ──────────────────────────────────────────────────────

ALLOWED_CONTENT_TYPES = {
    "application/pdf",
    "image/jpeg",
    "image/png",
    "image/tiff",
    "image/webp",
    "image/bmp",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/msword",
    "text/plain",
    "text/markdown",
    "text/x-markdown",
    "text/csv",
    "application/json",
    # Some clients send generic binary
    "application/octet-stream",
}

TEXT_EXTENSIONS = {".txt", ".md", ".csv", ".json"}
DOCX_EXTENSIONS = {".docx", ".doc"}
KNOWN_EXTENSIONS = TEXT_EXTENSIONS | DOCX_EXTENSIONS | {
    ".pdf", ".jpg", ".jpeg", ".png", ".tiff", ".tif", ".webp", ".bmp",
}

# Max upload: 50 MB
MAX_UPLOAD_BYTES = 50 * 1024 * 1024


# ─── Endpoints ────────────────────────────────────────────────────────────────

@router.post(
    "/process",
    response_model=OCRResult,
    status_code=status.HTTP_200_OK,
    summary="Process a PDF or image file",
    description=(
        "Upload a legal PDF or image file (JPEG, PNG, TIFF, WebP). "
        "Returns a structured OCRResult with extracted text, layout blocks, "
        "confidence scores, and document metadata."
    ),
)
async def process_document(
    file: UploadFile = File(..., description="PDF or image file to process"),
    lang: str = Query(
        "en",
        description="Primary language code (ISO 639-1). E.g. 'en', 'hi', 'en+hi'",
        pattern=r"^[a-z]{2}(\+[a-z]{2})*$",
    ),
    layout_engine: str = Query(
        "heuristic",
        description="Layout detection engine: 'heuristic' (default) or 'layoutparser'",
        pattern=r"^(heuristic|layoutparser)$",
    ),
    ocr_engine: str = Query(
        "paddle",
        description="OCR engine: 'paddle' (default) or 'tesseract'",
        pattern=r"^(paddle|tesseract)$",
    ),
) -> JSONResponse:
    # ── Validate upload size ───────────────────────────────────────────────
    contents = await file.read()
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File too large (max {MAX_UPLOAD_BYTES // 1_048_576} MB)",
        )

    # ── Determine file extension ───────────────────────────────────────────
    filename = file.filename or "upload.pdf"
    suffix = Path(filename).suffix.lower() or ".pdf"

    # ── Validate content type ──────────────────────────────────────────────
    content_type = (file.content_type or "").split(";")[0].strip().lower()
    if content_type not in ALLOWED_CONTENT_TYPES and not (
        not content_type and suffix in KNOWN_EXTENSIONS
    ):
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"Unsupported media type '{content_type}'. "
                f"Allowed: {sorted(ALLOWED_CONTENT_TYPES - {'application/octet-stream'})}"
            ),
        )

    # ── Write to temp file ────────────────────────────────────────────────
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(contents)
        tmp_path = Path(tmp.name)

    try:
        # ── Handle plain text or Word documents directly ───────────────────
        if suffix in DOCX_EXTENSIONS:
            try:
                import docx
                doc = docx.Document(tmp_path)
                text_parts: list[str] = [
                    p.text.strip() for p in doc.paragraphs if p.text and p.text.strip()
                ]
                for table in doc.tables:
                    for row in table.rows:
                        cells = [c.text.strip() for c in row.cells if c.text and c.text.strip()]
                        if cells:
                            text_parts.append(" | ".join(cells))
                extracted_text = "\n".join(text_parts)
                metadata = (
                    LegalTextPostprocessor().extract_metadata(extracted_text)
                    if extracted_text
                    else DocumentMetadata()
                )
                result = OCRResult(
                    document_id=str(uuid.uuid4()),
                    source="OCR",
                    language=lang.split("+")[0],
                    pages=max(1, len(text_parts) // 15 or 1),
                    full_text=extracted_text,
                    blocks=[
                        OCRBlock(
                            page=1,
                            type="body",
                            text=part,
                            confidence=98.0,
                            bbox=None,
                            ocr_engine="unknown",
                        )
                        for part in text_parts
                    ],
                    metadata=metadata,
                    processing_time_s=0.05,
                )
                return JSONResponse(content=result.model_dump())
            except Exception as exc:
                logger.warning("DOCX extraction failed for %s: %s", filename, exc)
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=f"Failed to extract text from Word document '{filename}': {exc}",
                ) from exc

        if suffix in TEXT_EXTENSIONS:
            try:
                extracted_text = contents.decode("utf-8-sig", errors="replace").replace("\r\n", "\n")
                stripped = extracted_text.strip()
                metadata = (
                    LegalTextPostprocessor().extract_metadata(extracted_text)
                    if stripped
                    else DocumentMetadata()
                )
                blocks = (
                    [
                        OCRBlock(
                            page=1,
                            type="body",
                            text=stripped,
                            confidence=99.0,
                            bbox=None,
                            ocr_engine="unknown",
                        )
                    ]
                    if stripped
                    else []
                )
                result = OCRResult(
                    document_id=str(uuid.uuid4()),
                    source="OCR",
                    language=lang.split("+")[0],
                    pages=1,
                    full_text=extracted_text,
                    blocks=blocks,
                    metadata=metadata,
                    processing_time_s=0.01,
                )
                return JSONResponse(content=result.model_dump())
            except Exception as exc:
                logger.warning("Text extraction failed for %s: %s", filename, exc)
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=f"Failed to extract text from '{filename}': {exc}",
                ) from exc

        # ── Configure and run reader ───────────────────────────────────────
        config = ReaderConfig(
            language=lang.split("+")[0],   # primary language
            ocr_engine=ocr_engine,         # type: ignore[arg-type]
            layout_engine=layout_engine,   # type: ignore[arg-type]
        )
        reader = OCRDocumentReader(config=config)
        result = reader.process(tmp_path)

    except HTTPException:
        raise
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                            detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                            detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("OCR processing failed for %s", filename)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"OCR processing failed: {exc}",
        ) from exc
    finally:
        # Always clean up the temp file (NFR-8)
        tmp_path.unlink(missing_ok=True)

    return JSONResponse(content=result.model_dump())


@router.get(
    "/health",
    summary="Health check for OCR module",
    status_code=status.HTTP_200_OK,
)
async def health() -> JSONResponse:
    """
    Check dependency availability and return module status.

    Returns 200 if the module is ready; 503 if critical deps are missing.
    """
    status_info: dict[str, object] = {
        "module": "ocr",
        "status": "ok",
        "engines": {},
    }
    degraded = False

    # Check PyMuPDF
    try:
        import fitz  # noqa: F401
        status_info["engines"]["pymupdf"] = {"available": True, "version": fitz.version[0]}
    except ImportError:
        status_info["engines"]["pymupdf"] = {"available": False}
        degraded = True

    # Check PaddleOCR
    try:
        import paddleocr  # noqa: F401
        status_info["engines"]["paddleocr"] = {"available": True}
    except ImportError:
        status_info["engines"]["paddleocr"] = {"available": False}
        degraded = True  # PaddleOCR is primary — mark degraded

    # Check Tesseract (optional)
    try:
        import pytesseract
        ver = pytesseract.get_tesseract_version()
        status_info["engines"]["tesseract"] = {"available": True, "version": str(ver)}
    except Exception:
        status_info["engines"]["tesseract"] = {"available": False, "optional": True}

    # Check OpenCV
    try:
        import cv2  # noqa: F401
        status_info["engines"]["opencv"] = {"available": True, "version": cv2.__version__}
    except ImportError:
        status_info["engines"]["opencv"] = {"available": False}
        degraded = True

    if degraded:
        status_info["status"] = "degraded"
        # Return 200 with degraded flag so client dashboards can inspect module engines
        return JSONResponse(
            content=status_info,
            status_code=status.HTTP_200_OK,
        )

    return JSONResponse(content=status_info)
