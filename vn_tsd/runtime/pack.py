from __future__ import annotations
from pathlib import Path
import zipfile
import hashlib

def zip_run_dir(run_dir: str | Path, zip_name: str = "run.zip") -> Path:
    """Zip a run folder into run.zip inside that folder. Same as classification."""
    run_dir = Path(run_dir)
    if (run_dir / "failure.json").exists():
        raise ValueError("Refusing to package a failed run as an inference handoff")
    out = run_dir / zip_name
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in run_dir.rglob("*"):
            relative = p.relative_to(run_dir)
            excluded = {".dataset", ".framework", "native", "wandb", "__pycache__", ".git"}
            if (p.is_file() and not p.is_symlink() and p.name not in (zip_name, zip_name + ".sha256")
                    and not any(part in excluded for part in relative.parts)
                    and not p.name.startswith(".env") and p.suffix != ".cache"):
                zf.write(p, arcname=str(p.relative_to(run_dir)))
    with zipfile.ZipFile(out) as zf:
        bad = zf.testzip()
        if bad:
            raise ValueError(f"Corrupt run archive member: {bad}")
    digest = hashlib.sha256()
    with out.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    out.with_name(out.name + ".sha256").write_text(f"{digest.hexdigest()}  {out.name}\n", encoding="utf-8")
    return out
