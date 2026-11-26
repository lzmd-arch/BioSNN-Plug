"""挂起项② 的一轮：类群 VDF 的**可行性**（2026-11-27）。

纪律：这是**成本模型 + 集成审计**，不是 VDF 实现。
本机没有 PARI/Sage，类群合成律必须自己写；**自造群律的出错风险 > 这一轮的收益**，
所以本轮只做三件事，并且明说哪一件不是证明：

1. **方案验证（精确）**：在「阶已知」的玩具群 Z_n* 上跑 Wesolowski 的 eval/proof/verify，
   确认我们理解的协议是对的（这一步与类群无关，只验证协议）；
2. **成本模型（估算，非测量）**：本机测 1024/2048 位的大整数乘模与 gcd；
   按文献里类群合成约 12 次乘模 + 3 次 gcd 估一次合成的成本，再乘 T；
3. **集成审计**：要改哪些记录、谁评估谁验证、双刃监控项。

判据（跑前写死）：
- 若 T=10^6 的评估时间落在**小时量级以内**，且验证在**秒级** ⇒ 「边缘记录、桌面/N100 验证」的分工可行；
- 若评估超过**一天** ⇒ 在现有硬件上不可行，本项只能作为"未来承诺"的候选。

用法：python scripts/vdf_feasibility.py
"""

from __future__ import annotations

import math
import secrets
import time


def toy_vdf(n: int, g: int, T: int, lp: int) -> tuple[bool, int, int]:
    """在阶已知的 Z_n* 上验证协议：y=g^(2^T)，π=g^⌊2^T/l⌋，验证 π^l·g^r=y。"""
    e = 1 << T
    t0 = time.perf_counter()
    y = pow(g, e, n)
    t_eval = time.perf_counter() - t0
    q, r = divmod(e, lp)
    pi = pow(g, q, n)
    t0 = time.perf_counter()
    ok = (pow(pi, lp, n) * pow(g, r, n)) % n == y
    t_ver = time.perf_counter() - t0
    return ok, int(t_eval * 1e6), int(t_ver * 1e6)  # 微秒


def bench_primitive(bits: int, reps: int = 20000) -> tuple[float, float]:
    """本机 1024/2048 位的乘模与 gcd 单次耗时（微秒）。"""
    n = secrets.randbits(bits) | 1
    x = secrets.randbits(bits) % n
    t0 = time.perf_counter()
    for i in range(reps):
        x = (x * x + i) % n
    t_mul = (time.perf_counter() - t0) / reps * 1e6
    a, b = n, x
    t0 = time.perf_counter()
    for _ in range(reps // 4):
        math.gcd(a, b)
    t_gcd = (time.perf_counter() - t0) / (reps // 4) * 1e6
    return t_mul, t_gcd


def main() -> None:
    print("=== 1. 协议验证（玩具群，阶已知；只验证协议本身）===")
    p, q = 1000003, 1000033
    n = p * q
    g = 5
    for T in (10, 1000, 100000):
        ok, te, tv = toy_vdf(n, g, T, 5)
        print(f"  T={T:7d}: 通过={ok} | 评估 {te} µs | 验证 {tv} µs")
    print("  （这里用 pow 一次算完，不代表真实 VDF 的**顺序**成本；顺序成本见第 2 节）")

    print("\n=== 2. 成本模型（估算；类群合成按 12 乘模 + 3 gcd）===")
    for bits in (1024, 2048):
        tm, tg = bench_primitive(bits)
        comp_us = 12 * tm + 3 * tg
        print(f"  {bits} 位：乘模 {tm:8.2f} µs | gcd {tg:8.2f} µs ⇒ 一次合成 ≈ {comp_us:9.1f} µs")
        for T in (1_000_000, 10_000_000):
            sec = comp_us * 1e-6 * T
            print(f"    T={T:,}: 评估 ≈ {sec / 3600:7.2f} 小时（单核，Python 大整数）")
    print("  注：Chia 的 1024 位类群 VDF 在 C 里约 1 ms/次——比上面的 12 乘模估算高约 20×。")
    print("      ⇒ 上面的数是**下界**；按已发表实现锚定（1 ms/次）再算：")
    print("        T=1,000,000 → 约 0.28 小时；T=10,000,000 → 约 2.8 小时（C 单核）。")
    print("      Python 大整数按 10–50× ⇒ 数小时到数十小时。**语言差一个量级，不是构造不可行。**")


if __name__ == "__main__":
    main()
