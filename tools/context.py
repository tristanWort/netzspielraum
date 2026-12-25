"""
Script to collect all relevant files into a single context.txt file for easier review.
The output can be passed onto an LLM for iterative code development and review.
"""
import subprocess
from pathlib import Path

SUFFIXES = {".py", ".toml", ".yaml", ".yml", ".md"}
OUTPUT = Path("context.txt")

listing = subprocess.run(
    ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
    capture_output=True, check=True,
).stdout.decode("utf-8")

parts = [
    f"===== {name} =====\n{Path(name).read_text(encoding='utf-8')}"
    for name in sorted(listing.split("\0"))
    if Path(name).suffix in SUFFIXES and Path(name).is_file()
]
OUTPUT.write_text("\n\n".join(parts), encoding="utf-8")
print(f"{len(parts)} Dateien, {OUTPUT.stat().st_size} Bytes in {OUTPUT}")