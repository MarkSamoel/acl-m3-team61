"""
load_kg.py - (re)build the Milestone 2 knowledge graph with the UNCHANGED kg/Create_kg.py.

Create_kg.py reads config.txt and the CSVs from its own folder. This wrapper points it at
data/raw and at the NEO4J_* values in .env instead, then runs its build_graph() as-is, so the
schema (labels, relationships, properties, directions) is exactly the Milestone 2 one.

    .venv\\Scripts\\python kg\\load_kg.py          (safe to re-run: everything is MERGEd)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "kg"))

from f1rag.config import data_dir, env  # noqa: E402  (also loads .env)

import Create_kg  # noqa: E402
from f1rag.retrieval.db import make_driver  # noqa: E402


class _GraphDatabase:          # same call Create_kg makes, with the certifi-trusting connection
    @staticmethod
    def driver(uri, auth):
        return make_driver(uri, auth)


Create_kg.GraphDatabase = _GraphDatabase
Create_kg.BASE_DIR = str(data_dir())
Create_kg.read_config = lambda path=None: {
    "URI": env("NEO4J_URI"), "USERNAME": env("NEO4J_USERNAME"),
    "PASSWORD": env("NEO4J_PASSWORD"), "DATABASE": env("NEO4J_DATABASE") or "",
}

if __name__ == "__main__":
    if not env("NEO4J_URI"):
        sys.exit("Set NEO4J_URI / NEO4J_USERNAME / NEO4J_PASSWORD in .env first.")
    Create_kg.main()      # expected final line: Done. Nodes: 51113, Relationships: 163510
