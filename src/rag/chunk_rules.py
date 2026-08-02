"""
Chunking for the data-quality rule documents.

Unlike Vixiomatic (fixed-size word chunking) or the original SOP Assistant
(numbered/all-caps header detection + 8-line fallback buffering), these
rule docs use consistent markdown headers ("## Rule X.X -- Title"), so
the natural chunk boundary is simply "one rule = one chunk". No fallback
buffering is needed because every section here already has a clear header
-- matching the chunking strategy to how the source is actually
structured, rather than defaulting to a fancier method without a reason.
"""

import re
from pathlib import Path


def chunk_rule_documents(rules_dir: str) -> list[dict]:
    """
    Returns a list of chunks, each: {id, rule_ref, title, text, source_file}
    """
    chunks = []
    rule_files = sorted(Path(rules_dir).glob("*.md"))

    for filepath in rule_files:
        content = filepath.read_text(encoding="utf-8")
        # Split on markdown "## " headers, keeping the header with its section
        sections = re.split(r"\n(?=## )", content)

        for section in sections:
            section = section.strip()
            if not section or not section.startswith("## "):
                continue  # skip the top-level "# Title" preamble

            header_line = section.splitlines()[0]
            # e.g. "## Rule 1.1 — Weight must be positive"
            match = re.match(r"## (Rule [\d.]+) — (.+)", header_line)
            rule_ref = match.group(1) if match else header_line.replace("## ", "")
            title = match.group(2) if match else ""

            chunks.append({
                "id": f"{filepath.stem}::{rule_ref}",
                "rule_ref": rule_ref,
                "title": title,
                "text": section,
                "source_file": filepath.name,
            })

    return chunks


if __name__ == "__main__":
    chunks = chunk_rule_documents("data/rules")
    print(f"Chunked {len(chunks)} rules from data/rules/\n")
    for c in chunks:
        print(f"[{c['id']}] {c['title']}")
