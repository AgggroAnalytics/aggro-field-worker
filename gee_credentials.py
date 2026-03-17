"""
Resolve GEE credentials before the worker starts.

If GEE_CREDENTIALS_ENC is set (path to a SOPS-encrypted JSON file), decrypt it
to a temp file and set GOOGLE_APPLICATION_CREDENTIALS. Requires `sops` on PATH
and an age key (SOPS_AGE_KEY_FILE or at secrets/sops/age.key relative to cwd).
If GOOGLE_APPLICATION_CREDENTIALS is already set, this does nothing.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def _default_age_key_path() -> str | None:
    cwd = Path.cwd()
    for candidate in (
        cwd / "secrets" / "sops" / "age.key",
        cwd / "aggro-field-worker" / "secrets" / "sops" / "age.key",
    ):
        if candidate.is_file():
            return str(candidate)
    return None


def ensure_gee_credentials() -> None:
    if os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
        print("[gee-credentials] GOOGLE_APPLICATION_CREDENTIALS already set", file=sys.stderr, flush=True)
        return

    enc_path = os.environ.get("GEE_CREDENTIALS_ENC")
    if not enc_path:
        raise RuntimeError(
            "GEE credentials not configured. Set GOOGLE_APPLICATION_CREDENTIALS (path to service account JSON) "
            "or GEE_CREDENTIALS_ENC (path to SOPS-encrypted JSON)."
        )
    if not os.path.isfile(enc_path):
        raise RuntimeError(f"GEE_CREDENTIALS_ENC={enc_path!r} but file does not exist.")

    if not shutil.which("sops"):
        raise RuntimeError("'sops' is not installed or not on PATH. Required for GEE credential decryption.")

    key_file = os.environ.get("SOPS_AGE_KEY_FILE") or _default_age_key_path()
    if not key_file or not os.path.isfile(key_file):
        raise RuntimeError(
            f"Age key not found. Set SOPS_AGE_KEY_FILE or place it at secrets/sops/age.key. "
            f"Checked: SOPS_AGE_KEY_FILE={os.environ.get('SOPS_AGE_KEY_FILE')!r}, "
            f"auto-detected={key_file!r}"
        )

    env = {**os.environ, "SOPS_AGE_KEY_FILE": key_file}
    result = subprocess.run(
        ["sops", "-d", "--output-type", "json", enc_path],
        capture_output=True,
        text=True,
        env=env,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"SOPS decryption failed for {enc_path}: {result.stderr or result.stdout}"
        )

    fd, path = tempfile.mkstemp(suffix=".json", prefix="gee-credentials-")
    try:
        os.write(fd, result.stdout.encode())
        os.close(fd)
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = path
        print(f"[gee-credentials] decrypted → GOOGLE_APPLICATION_CREDENTIALS={path}", file=sys.stderr, flush=True)
    except Exception:
        os.close(fd)
        try:
            os.unlink(path)
        except OSError:
            pass
        raise
