"""Create the paper-only distribution from a whitelist, excluding all build products."""

import hashlib
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

root = Path(__file__).resolve().parents[1]
files = [
    root / f
    for f in ("IEEEtran.cls", "README.md", "main.tex", "main.pdf", "Makefile", "references.bib")
]
for directory in ("sections", "figures", "tables", "provenance", "scripts"):
    files.extend(
        p
        for p in (root / directory).iterdir()
        if p.is_file() and not p.is_symlink() and not p.name.startswith(".")
    )
with ZipFile(
    root / "wuji-report-v0.zip", "w", compression=ZIP_DEFLATED, compresslevel=9
) as archive:
    checksums = []
    for path in sorted(files):
        name = path.relative_to(root).as_posix()
        archive.write(path, name)
        checksums.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {name}\n")
    archive.writestr("SHA256SUMS", "".join(checksums))
print(f"Packaged {len(files)} files")
