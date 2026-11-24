"""项目路径：代码在 src/ 下，数据在 data/ 下，产物在 artifacts/ 下。"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data"
SYNTHETIC_DIR = DATA_DIR / "synthetic"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
VERIFICATION_DIR = ARTIFACTS_DIR / "verification"
REPORTS_DIR = ARTIFACTS_DIR / "reports"
RUNS_DIR = ARTIFACTS_DIR / "runs"

for _d in (DATA_DIR, SYNTHETIC_DIR, ARTIFACTS_DIR, VERIFICATION_DIR, REPORTS_DIR, RUNS_DIR):
    _d.mkdir(parents=True, exist_ok=True)
