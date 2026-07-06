"""Message signing for A2A protocol security.

Provides HMAC-SHA256 signing and verification for inter-agent messages,
supporting the threat model described in Section 8.4. Uses deterministic
JSON serialization to ensure consistent signatures.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from typing import Any


def _canonical_json(payload: Any) -> bytes:
    """Produce a deterministic JSON byte string for signing.

    Args:
        payload: The data to serialize.

    Returns:
        UTF-8 encoded JSON bytes with sorted keys, no extra whitespace.
    """
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def sign_message(payload: Any, secret_key: str) -> str:
    """Sign a message payload with HMAC-SHA256.

    Args:
        payload: The message payload to sign.
        secret_key: The shared secret key.

    Returns:
        Hex-encoded HMAC-SHA256 signature.
    """
    canonical = _canonical_json(payload)
    return hmac.new(
        secret_key.encode("utf-8"),
        canonical,
        hashlib.sha256,
    ).hexdigest()


def verify_message(payload: Any, signature: str, secret_key: str) -> bool:
    """Verify a message signature.

    Uses constant-time comparison to prevent timing attacks.

    Args:
        payload: The message payload.
        signature: The hex-encoded signature to verify.
        secret_key: The shared secret key.

    Returns:
        True if the signature is valid, False otherwise.
    """
    expected = sign_message(payload, secret_key)
    return hmac.compare_digest(expected, signature)
