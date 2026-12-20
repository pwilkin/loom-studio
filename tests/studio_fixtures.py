"""Optional programs used by the integration tests."""
import os
from pathlib import Path

SOURCE = Path(os.environ.get("LOOM_SOURCE", Path(__file__).resolve().parents[2] / "hrx-system/loom"))
EXAMPLES = SOURCE / "docs/examples"
QWEN = SOURCE / "models/qwen3.8-27b-hybrid/program/llm.loom"
NEMO = Path(os.environ.get("LOOM_STUDIO_NEMO", SOURCE / "models/nemochonk"))
