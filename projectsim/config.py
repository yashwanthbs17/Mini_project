from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "projectsim.db"
SEED_CSV = DATA_DIR / "bit_ise_projects_2019_2025.csv"
PAIRS_CSV = DATA_DIR / "validation_pairs.csv"

MODEL_NAME = "all-MiniLM-L6-v2"

# Synopsis, slide 14:  S = alpha*S_sem + (1-alpha)*S_lex ; alpha starts near 0.6-0.7
# Bands: S < 0.65 Not Similar | 0.65 <= S < 0.85 Needs Review | S >= 0.85 Similar
DEFAULTS = {"alpha": 0.65, "review": 0.65, "similar": 0.85, "top_k": 5}

# Weight applied to TF-IDF features made only of generic words ("using", "based", "system" ...)
GENERIC_WEIGHT = 0.4

LABELS = ["Not Similar", "Needs Review", "Similar"]          # ordered low -> high
DECISION = {"Not Similar": "Accept", "Needs Review": "Modify", "Similar": "Reject"}
