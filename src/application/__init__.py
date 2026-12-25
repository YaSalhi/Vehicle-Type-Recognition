"""Application de démonstration : interface image (et vidéo/webcam, extension facultative)."""
from src.application.image_interface import (
    CLASS_LABELS,
    HESITATION_MARGIN,
    ImageInputError,
    ImageResult,
    classify_image,
    crop_roi,
    draw_roi,
    get_predictor,
    model_view,
    read_image,
    roi_from_fractions,
    scores_table,
    validate_roi,
)

__all__ = [
    "CLASS_LABELS",
    "HESITATION_MARGIN",
    "ImageInputError",
    "ImageResult",
    "classify_image",
    "crop_roi",
    "draw_roi",
    "get_predictor",
    "model_view",
    "read_image",
    "roi_from_fractions",
    "scores_table",
    "validate_roi",
]
