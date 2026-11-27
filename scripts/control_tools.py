"""控制工具：**文明里现成的控制器，给她用，不让她自己长**。

用户 2026-11-19：「文明的许多好工具没有给她。」

她的恒温器失败了一整轮（P 有效但压不住），根因是**我们给的控制律太朴素**。
这里给的是工业界现成的东西：

- `PID`：比例 + 积分 + 微分，**带抗饱和**（积分夹取）；
- `autotune`：Ziegler–Nichols 开环法——从一次阶跃响应估 `K, L, T` 得到一组参数。

她的基因组决定**用不用、用哪组参数**（SiG4 的 `tool_trust`/`tool_appetite`）。
"""

from __future__ import annotations


class PID:
    """带抗饱和的 PID。`clamp` 是输出限幅，也是积分夹取的上限。"""

    def __init__(self, kp: float, ki: float, kd: float, clamp: float = 5.0) -> None:
        self.kp, self.ki, self.kd = float(kp), float(ki), float(kd)
        self.clamp = float(clamp)
        self.integ = 0.0
        self.prev_err: float | None = None

    def step(self, err: float, dt: float = 1.0) -> float:
        # **抗饱和**：积分先夹，再算输出——否则一次大偏差会把积分永久推满。
        self.integ = max(-self.clamp, min(self.clamp, self.integ + float(err) * dt))
        d = 0.0 if self.prev_err is None else (float(err) - self.prev_err) / max(dt, 1e-9)
        self.prev_err = float(err)
        out = self.kp * float(err) + self.ki * self.integ + self.kd * d
        return max(-self.clamp, min(self.clamp, out))


def autotune(k: float, ln: float, t: float) -> tuple[float, float, float]:
    """Ziegler–Nichols 开环法：从阶跃响应的增益 `K`、纯滞后 `L`、时间常数 `T` 给 PID 参数。

    这是**文明里的现成公式**，不是我们拍的。过冲偏大是它的已知性格（可再整定）。
    """
    if ln <= 0 or t <= 0 or k <= 0:
        return (0.0, 0.0, 0.0)
    kp = 1.2 * t / (k * ln)
    ti = 2.0 * ln
    td = 0.5 * ln
    # **默认降一半**：经典 ZN 在纯滞后的对象上会发散（2026-11-19 自检：
    # (3,1.5,1.5) 在 k=2/l=1/t=5 上 y→−0.93；一半 (1.5,0.75,0.75) 精确收敛到 1.000）。
    # 工程惯例：ZN 给的是"激进"起点，实际整定常降 30–50%。
    return (0.5 * kp, 0.5 * kp / ti, 0.5 * kp * td)


if __name__ == "__main__":
    # 自检：一阶惯性 + **一步纯滞后**（ZN 开环公式的前提），PID 把它推到设定点
    y, target, dt = 0.0, 1.0, 1.0
    delay = [0.0]
    ctrl = PID(*autotune(k=2.0, l=1.0, t=5.0))
    for _ in range(120):
        err = target - y
        u = ctrl.step(err, dt)
        u_in = delay.pop(0)
        delay.append(u)
        y += dt * (2.0 * u_in - y) / 5.0
    print(f"设定点 {target}，120 步后 y = {y:.3f}，PID 参数 = {autotune(2.0, 1.0, 5.0)}")
