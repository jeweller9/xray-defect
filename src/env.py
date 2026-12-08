"""Environment variable helpers with fail-fast semantics.

Audit reference: S6 (hardcoded credentials + silent fallback).
"""
import os


def require_env(name: str, purpose: str = "") -> str:
    """Return environment variable or raise RuntimeError with clear message.

    Prevents silent fallback to hardcoded defaults (e.g. `xray:xray` DB creds).
    """
    value = os.getenv(name)
    if not value:
        hint = f" {purpose}" if purpose else ""
        raise RuntimeError(
            f"{name} environment variable is required.{hint} "
            f"Set it in .env, docker-compose.yml, or via `export {name}=...`."
        )
    return value
