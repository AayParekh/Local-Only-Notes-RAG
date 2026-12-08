from pathlib import Path
import re

CORE = Path(__file__).resolve().parents[1] / "src" / "journal_rag" / "core"


def test_core_imports_only_core_and_config():
    """The answer path must not depend on the app, the evaluation scripts or the tag side project."""
    pattern = re.compile(r"^\s*(?:from|import) journal_rag\.(\w+)", re.M)
    bad = [(p.name, pkg) for p in CORE.glob("*.py") for pkg in pattern.findall(p.read_text())
           if pkg not in ("core", "config")]
    assert bad == []
