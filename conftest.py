import sys
from pathlib import Path

ROOT = Path(__file__).parent
for sub in ["src", "src/agent", "src/rag", "src/api", "src/mcp_server"]:
    sys.path.insert(0, str(ROOT / sub))
