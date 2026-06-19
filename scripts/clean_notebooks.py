"""Strip notebook outputs and metadata for a cleaner GitHub repo."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def clean_notebook(path: Path) -> tuple[int, int]:
    with path.open(encoding="utf-8") as f:
        nb = json.load(f)

    before = path.stat().st_size
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None

    nb.setdefault("metadata", {})
    nb["metadata"].pop("widgets", None)

    with path.open("w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
        f.write("\n")

    after = path.stat().st_size
    return before, after


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    for path in sorted(root.rglob("*.ipynb")):
        if ".ipynb_checkpoints" in str(path):
            continue
        before, after = clean_notebook(path)
        print(f"{path.name}: {before / 1024 / 1024:.2f} MB -> {after / 1024:.1f} KB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
