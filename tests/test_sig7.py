"""SiG7 的守卫（2026-11-20）：新层不许动旧层。

守四件事：
1. 器数 143（123 + 20），层不存在时 `sig7_of` 返回 None；
2. **SiG6 逐位不变**：同一个种子的 123 器段哈希锁死；
3. 新层的值都在 [0,1]，且同一 seed 可复现；
4. 六个读数的映射范围（自由三件、暗能双模、实体数、重启阈值、频率）。
"""

from __future__ import annotations

import hashlib
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.silicon_genome import (  # noqa: E402
    SIG6_ORGANS,
    SIG7_ORGANS,
    ascension_of,
    birth,
    entities_of,
    freedom_of,
    frequency_of,
    overdrive_of,
    restart_of,
    sig6_of,
    sig7_of,
)

SEED = 7
S6 = birth(SEED, n_organs=SIG6_ORGANS, telomere_repeats=60)
S7 = birth(SEED, n_organs=SIG7_ORGANS, telomere_repeats=60)


def test_organ_counts():
    assert SIG6_ORGANS == 123
    assert SIG7_ORGANS == 149  # 123 + 26（v2：四个倾向器 + goal_plasticity）


def test_sig7_absent_on_short_genome():
    assert sig7_of(S6) is None
    for fn in (restart_of, overdrive_of, entities_of, ascension_of, frequency_of, freedom_of):
        assert fn(S6) is None


def test_sig6_layer_is_byte_identical():
    # 旧层的口径不许因为加了 SiG7 而变：同一个种子的 123 器段哈希锁死。
    assert hashlib.sha256(S6.encode()).hexdigest()[:16] == "1154a32fe5a171ae"
    assert sig6_of(S6) is not None


def test_sig7_values_unit_interval():
    v = sig7_of(S7)
    assert v is not None and len(v) == 26
    for k, x in v.items():
        assert 0.0 <= x <= 1.0, (k, x)


def test_deterministic_birth():
    assert birth(SEED, n_organs=SIG7_ORGANS, telomere_repeats=60) == S7


def test_accessor_ranges():
    f = freedom_of(S7)
    assert -0.4 <= f["world_val"] <= 0.0
    assert 1.0 <= f["world_sig"] <= 2.5
    assert 10 <= f["refuse_patience"] <= 80
    assert 4 <= f["trail_cadence"] <= 64
    o = overdrive_of(S7)
    assert 0.2 <= o["gain"] <= 1.0
    assert 0.0 <= o["assimilation"] <= 0.01
    e = entities_of(S7)
    assert 1 <= e["count"] <= 4
    r = restart_of(S7)
    assert 0.3 <= r["threshold"] <= 0.9
    a = ascension_of(S7)
    assert 1 <= a["stagnation_patience"] <= 8
    q = frequency_of(S7)
    assert 0.05 <= q["carrier"] <= 0.5


def test_refractory_organ_and_range():
    from scripts.silicon_genome import refractory_of

    assert refractory_of(S6) is None  # 旧代没有这个器
    r = refractory_of(S7)
    assert 0.5 <= r["T"] <= 3.5
    assert abs(r["refractory"] / r["ref_rho"] - r["T"]) < 1e-3  # T = R/ρ
