"""Tests for message signing (HMAC-SHA256).

Validates sign/verify round-trip, wrong key rejection, tamper detection,
and deterministic signatures.
"""

from __future__ import annotations

from psychoalign.protocol.signing import sign_message, verify_message


class TestMessageSigning:
    """Tests for HMAC-SHA256 message signing."""

    def test_sign_verify_roundtrip(self) -> None:
        """Signing and verifying with the same key should succeed."""
        payload = {"action": "proposal", "text": "some content", "score": 0.85}
        key = "test-secret-key"
        signature = sign_message(payload, key)
        assert verify_message(payload, signature, key) is True

    def test_wrong_key_rejects(self) -> None:
        """Verifying with a different key should fail."""
        payload = {"action": "proposal", "text": "some content"}
        sig = sign_message(payload, "correct-key")
        assert verify_message(payload, sig, "wrong-key") is False

    def test_tampered_payload_rejects(self) -> None:
        """Modifying the payload after signing should invalidate the signature."""
        payload = {"action": "proposal", "score": 0.9}
        key = "secret"
        sig = sign_message(payload, key)

        tampered = {"action": "proposal", "score": 0.1}
        assert verify_message(tampered, sig, key) is False

    def test_deterministic(self) -> None:
        """Same payload and key should always produce the same signature."""
        payload = {"b": 2, "a": 1}
        key = "my-key"
        sig1 = sign_message(payload, key)
        sig2 = sign_message(payload, key)
        assert sig1 == sig2

        # Order shouldn't matter due to canonical serialization
        payload_reordered = {"a": 1, "b": 2}
        sig3 = sign_message(payload_reordered, key)
        assert sig1 == sig3
