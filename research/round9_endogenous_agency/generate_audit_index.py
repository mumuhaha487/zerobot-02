"""Extract exact AST line ranges and SHA-256 checksums for AUDIT_INDEX.md verification."""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> None:
    py_files = sorted(ROOT.rglob("*.py"))
    for p in py_files:
        rel = p.relative_to(ROOT).as_posix()
        src = p.read_text(encoding="utf-8")
        sha = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        n_lines = len(src.splitlines())
        tree = ast.parse(src, filename=str(p))
        print(f"FILE: {rel} ({n_lines} lines, sha256[:16]={sha})")
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                print(f"  class {node.name}: L{node.lineno}-L{node.end_lineno}")
                for item in node.body:
                    if isinstance(item, ast.FunctionDef):
                        print(f"    def {item.name}: L{item.lineno}-L{item.end_lineno}")
            elif isinstance(node, ast.FunctionDef):
                print(f"  def {node.name}: L{node.lineno}-L{node.end_lineno}")
        print()


if __name__ == "__main__":
    main()
