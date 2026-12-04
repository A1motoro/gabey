"""Package only code, frozen fixtures and public documentation; exclude local memory."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def main():
    root = Path(__file__).resolve().parents[1]
    output = root / "outputs/idea2-gpu/gabey_idea2.zip"
    output.parent.mkdir(parents=True, exist_ok=True)
    files = []
    for dirname in ("src", "experiments", "tests"):
        files.extend(
            p
            for p in (root / dirname).rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".pyo")
        )
    files.extend(
        root / name
        for name in (
            "README.md",
            "requirements.txt",
            "pyproject.toml",
            "docs/idea2_deep_ensemble.md",
            "docs/idea2_validation.md",
            "docs/interfaces.md",
            "docs/extension_ideas_steelman.md",
            "docs/gpu_extension_ideas.md",
            "scripts/run_idea2_gpu.py",
            "scripts/verify_idea2.py",
        )
    )
    files.extend(p for p in (root / "outputs/logs/idea2-validation").glob("*") if p.is_file())
    with ZipFile(output, "w", ZIP_DEFLATED) as archive:
        for path in sorted(set(files)):
            archive.write(path, Path("gabey") / path.relative_to(root))
    print(output)


if __name__ == "__main__":
    main()
