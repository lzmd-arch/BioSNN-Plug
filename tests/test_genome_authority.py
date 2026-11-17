"""基因组权威：**它到底指挥她，还是只是她的身体**

用户 2026-11-17 问：「先检查一下基因组本身是否有指挥她的风险」。
检查出的不是"基因组在指挥"，而是**权威倒置**：

- 快照里躺着的 `C_f_target`（稳态目标）**没有接线**，引擎替所有人硬编码 0.08；
- 另外十个字段被解码、被存档、被校验，**一次都没传给引擎**。

这一批测试守三件事：

1. **接线了的字段真的会改变动力学**（不是又一个空转的旋钮）；
2. **没接线的字段有一份显式登记**，加字段必须当场决定它归哪边；
3. **别的层拥有的字段，历史不许改写**（否则同一件事有两个来源，它们会分叉）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="无 torch 的 CI 腿跳过")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import genome_vault as vault  # noqa: E402
from scripts.genome_codec import default_layout  # noqa: E402
from scripts.genome_history import HistoryAxis  # noqa: E402
from scripts.m6_pools import run_spont  # noqa: E402

INT = {"N", "L", "DEG", "RAD", "V", "K_pools", "field_radius", "refractory"}

#: **显式登记：这些字段今天不驱动她，以及为什么。**
#: 加一个基因组字段而不更新这张表 ⇒ `test_every_field_is_classified` 会红。
#: 这不是"可以忽略"，是"我们欠一笔账，且账目可见"。
INERT = {
    "MAGIC": "定宽头：自证用",
    "SPECIES": "物种条码：身份用",
    "SENTINEL": "哨兵：身份用",
    "S_net": "种子：已由 net_seed 直接给引擎",
    "NOTES": "内含子：只写不读（记账）",
    "TAIL": "校验和：自证用",
    "C_leak": "引擎里 leak 由 hetero_tau 生成，没有独立入口",
    "C_theta": "引擎的阈值是归一化结构，没有参数入口",
    "C_refractory": "同上：不应期是结构量",
    "C_struct_q": "结构因子：引擎尚未使用",
    "C_a_plus": "STDP 正支：随 `stdp_eta` 一起，见下",
    "C_a_minus": "STDP 负支：同上",
    "C_amp_gate": "**实测接上会杀死动力学**：v2 试接线后 D 恒为 1.0、量子时间 0.00（8 纪元一整套读数不动）",
    "C_stdp_eta": "同上：与 `amp_gate` 一起接时动力学塌掉；分开检验之前不许接线",
}
#: **已接线**（直接进 `run_spont` / `build_pools` 或判定）
WIRED = {
    "C_N": "神经元数",
    "C_L": "网格边长",
    "C_DEG": "入度",
    "C_RAD": "半径",
    "C_V": "词表",
    "C_K_pools": "池数",
    "C_beta": "同池偏置",
    "C_p_long": "长程比例",
    "C_i_pace": "起步电流（本轮接线）",
    "C_p_pace": "起步概率（本轮接线）",
    "C_g_field": "全局场增益",
    "C_g_local": "局部抑制增益",
    "C_field_radius": "场半径",
    "C_telomere_t0": "端粒预算",
    "C_f_target": "稳态目标发放率（本轮接线）",
}


def _layout():
    return default_layout(vault.CONSTANTS, {"net": 3}, int_constants=INT)


def test_every_field_is_classified() -> None:
    """每个字段要么已接线、要么在 `INERT` 里登记了理由。**不许有第三种。**"""
    names = [t[0] for t in _layout()]
    missing = [n for n in names if n not in WIRED and n not in INERT]
    assert not missing, f"未分类的基因组字段：{missing}"


def test_f_target_actually_changes_the_dynamics() -> None:
    """接线了的旋钮必须真的改变动力学——**空转的旋钮今晚已经栽过两次**。"""
    dev = "cpu"
    a = run_spont(3, 0.5, 0, 0.7, 0.02, dev, 4, 0.0, 0.0, -1.0, t_spont=64, record_len=32)
    b = run_spont(
        3, 0.5, 0, 0.7, 0.02, dev, 4, 0.0, 0.0, -1.0, t_spont=64, record_len=32, f_target=0.03
    )
    assert not torch.equal(a[0], b[0]), "改 f_target 后发放逐位相同 ⇒ 它没接线"


def test_history_cannot_rewrite_fields_owned_by_another_layer() -> None:
    """别的层拥有的字段，历史不许改。否则同一件事有两个来源，它们会分叉。"""
    from scripts.genome_codec import Genome, decode_genome

    vals = dict(vault.CONSTANTS)
    vals["net"] = 3
    g = Genome.build(vals, _layout())
    excl = ("C_g_local",)
    changed_excluded = 0
    changed_other = 0
    for k in range(64):
        out, _ = HistoryAxis.edit_of(g, vals, f"{k:016d}", tol=10.0, exclude=excl)
        if decode_genome(out.homolog_a.plus, g.layout)["g_local"] != vals["g_local"]:
            changed_excluded += 1
        if out.homolog_a.plus != g.homolog_a.plus:
            changed_other += 1
    assert changed_other > 0, "64 次写回一次都没改成 ⇒ 这条测试什么也没测"
    assert changed_excluded == 0, "被排除的字段仍然被改写了"


def test_carrier_roundtrips_her_own_readings() -> None:
    """载里记的是她的原文，可以逐位读回来——那是「她的历史」与「我们的摘录」的区别。"""
    from scripts.silicon_genome import CARRIER_MAX, decode_reading, encode_reading

    basis = ("D", "firing")
    vals = {"D": 6.727, "firing": 0.0843}
    seq = encode_reading(vals, basis)
    back = decode_reading(seq, basis)
    assert set(back) == {"D", "firing"}
    assert abs(back["D"] - 6.727) < 1.0 / 500
    assert abs(back["firing"] - 0.0843) < 1.0 / 500
    assert back["D"] <= CARRIER_MAX


def test_carrier_records_only_what_she_can_see() -> None:
    """记哪几个量由她的 `基` 决定——不由我们挑。"""
    from scripts.silicon_genome import decode_reading, encode_reading

    vals = {"D": 6.7, "E": 0.5, "firing": 0.08, "top_share": 0.3}
    assert set(decode_reading(encode_reading(vals, ("E",)), ("E",))) == {"E"}
    assert set(decode_reading(encode_reading(vals, ("D", "top_share")), ("D", "top_share"))) == {
        "D",
        "top_share",
    }
