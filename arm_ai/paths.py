from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
PLACEHOLDER_MODEL = MODELS_DIR / "arm_placeholder.xml"
CAD_MODEL = MODELS_DIR / "arm_cad.xml"


def default_model_path() -> Path:
    """Use the CAD-based model if it exists; otherwise fall back to the placeholder."""
    for path in (CAD_MODEL, PLACEHOLDER_MODEL):
        if path.exists():
            return path
    raise FileNotFoundError(
        "No model found. Generate models/arm_cad.xml with tools/adapt_fusion_mjcf.py "
        "(if you exported an XML from Fusion) or with tools/build_mjcf.py (if you exported STLs)."
    )
