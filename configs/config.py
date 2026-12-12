"""Edit paths/task here; run Python entry points without CLI options."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
TASK = 'classification'  # classification / regression
DATASET = 'HemoPI2_2025'  # or Combined7179_clean
DEVICE = 'cpu'
FEATURE_DIR = ROOT / 'features'  # local-only; alternatively point to an existing cache root
ESM_MODEL = 'facebook/esm2_t6_8M_UR50D'  # model ID or your external local model directory
SS3_INPUT_DIR = ROOT / 'ss3_inputs'  # local NetSurfP exports, never published
ALLOW_MISSING_STRUCTURE = False  # explicit fallback only; not identical to full-structure paper evaluation
PREDICT_INPUT = None
PREDICT_ESM_CACHE = None
PREDICT_SS3_JSON = None
