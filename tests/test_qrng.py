"""出生熵的守卫：**消费一次、只留承诺、原文不落任何地方**。"""

from __future__ import annotations

import pytest

from scripts import qrng


def test_mix_is_deterministic_and_order_sensitive():
    a = qrng.mix(b"local-1", b"quantum")
    b = qrng.mix(b"local-1", b"quantum")
    c = qrng.mix(b"local-2", b"quantum")
    assert a == b and a != c
    assert len(a) == 32


def test_mix_without_quantum_still_works():
    """量子源不可用时**不算失败**，但会如实标注。"""
    a = qrng.mix(b"local", None)
    assert len(a) == 32 and a != qrng.mix(b"local", b"q")


def test_birth_entropy_consumes_once():
    e = qrng.BirthEntropy(allow_network=False)
    assert e.source == "os"
    _ = e.seed
    with pytest.raises(RuntimeError):
        _ = e.seed


def test_birth_entropy_wipe_blocks_seed():
    e = qrng.BirthEntropy(allow_network=False)
    e.wipe()
    with pytest.raises(RuntimeError):
        _ = e.seed


def test_commitment_verifies_but_does_not_reveal():
    e = qrng.BirthEntropy(allow_network=False)
    raw = e.seed.to_bytes(qrng.BIRTH_BYTES, "big")
    assert e.verify(raw)
    assert not e.verify(b"\x00" * qrng.BIRTH_BYTES)
    assert len(e.commitment) == 64


def test_repr_never_contains_raw_bytes():
    e = qrng.BirthEntropy(allow_network=False)
    raw = e.seed.to_bytes(qrng.BIRTH_BYTES, "big")
    text = repr(e) + str(e.commitment)
    assert raw.hex() not in text
    assert raw.hex()[:16] not in text


def test_two_births_differ():
    a = qrng.BirthEntropy(allow_network=False)
    b = qrng.BirthEntropy(allow_network=False)
    assert a.commitment != b.commitment
