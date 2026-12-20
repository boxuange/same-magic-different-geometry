"""Check the published files. Uses only the Python standard library."""
from hashlib import sha256
from pathlib import Path
import re
import sys


def main():
    root = Path(__file__).resolve().parent
    manifest = (root / "manifest.sha256").read_bytes().replace(b"\r\n", b"\n")
    expected = set()
    errors = []
    for line in manifest.decode("utf-8").splitlines():
        digest, sep, name = line.partition("  ")
        path = root / name
        if (not sep or not re.fullmatch("[0-9a-f]{64}", digest)
                or name in expected or not path.resolve().is_relative_to(root)):
            errors.append(f"Invalid checksum entry: {line}")
            continue
        expected.add(name)
        if not path.is_file():
            errors.append(f"Missing: {name}")
            continue
        data = path.read_bytes()
        if path.suffix in {".json", ".py", ".md", ".txt"}:
            data = data.replace(b"\r\n", b"\n")
        if sha256(data).hexdigest() != digest:
            errors.append(f"Changed: {name}")
    if not expected or errors:
        print("\n".join(errors) or "Empty manifest", file=sys.stderr)
        return 1
    print(f"PASS: {len(expected)} files match manifest.sha256.")
    print(f"Manifest SHA-256 (LF): {sha256(manifest).hexdigest()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
