"""Count words in SUBMISSION.md (the brief caps it at 800). Exit 1 if over the limit."""

import re
import sys
from pathlib import Path

LIMIT = 800
text = Path(sys.argv[1] if len(sys.argv) > 1 else "SUBMISSION.md").read_text(encoding="utf-8")
text = re.sub(r"`([^`]*)`", r"\1", text)  # inline code counts as its words
words = re.findall(r"[A-Za-z0-9][\w'’.%×/+-]*", text)
print(f"SUBMISSION.md: {len(words)} words (limit {LIMIT})")
sys.exit(0 if len(words) <= LIMIT else 1)
