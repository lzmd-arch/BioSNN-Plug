// 步进内核 v6（P3.7 前向段）：照 `run_spont` 的表达式顺序与常数，输入期 + 自发期，支持 B>1。
//
// **常驻会话**：静态量（权重/接线/漏电/pace）只在 SETUP 时进一次，
// 之后每个 TICK 只传增益与 token，状态（v/ref/z/thr/fat/f_run）留在内核里。
// 每 4 步的往返从 ~4.8 MB 降到 ~0.3 MB。
//
// 逐位规则（承接 P3.2/P3.5/P3.7）：
//   1. 常数由头部给（含 `om_fat`、`glocal`），Rust 侧不重算 `1-x`；
//   2. 关联顺序逐字照抄：`nv = ((leak*v + cur) + rec) - z*reset`；
//   3. 不复用 FMA；`phk` 用 `sum * recip`（池大小为 2 的幂时与 matmul 逐位相同）；
//   4. 状态跨段传递（`fat`、`f_run`、`gain` 都是状态）。
use rayon::prelude::*;

const MAGIC: u32 = 0x5153_3338; // "Q338"

//: **与 `m6_pools.sinf_poly` 同一串运算**（2026-11-28）：只由乘/加/取整组成，
//: 顺序两边照抄 ⇒ 构造上逐位相同。`torch.sin` 走 SLEEF，与任何手写实现差 1 ulp。
const SIN_INV_PI: f32 = 0.3183098861837907;
const SIN_PI_A: f32 = 3.140625;
const SIN_PI_B: f32 = 0.0009676535897932385;
const SIN_C3: f32 = -1.0 / 6.0;
const SIN_C5: f32 = 1.0 / 120.0;
const SIN_C7: f32 = -1.0 / 5040.0;
const SIN_C9: f32 = 1.0 / 362880.0;

/// `e^x` 的多项式实现，**两边逐位相同**（孪生版在 `scripts/m6_pools.py::expf_poly`）。
/// 只由 `+ − ×` 与 `clamp` 组成，**不调用任何 libm**。
///
/// 为什么必须共用一份：`torch.exp` 与 msvcrt 的 `expf`（Rust 链的就是它）在 [−2, 0.2] 上
/// **20001 个采样点里有 683 个（3.4%）差 1 ulp**。增益是乘性递推，1 ulp 会分叉轨迹，
/// 所以要么两边同式，要么这一项永远搬不进内核。
///
/// 做法：`t = clamp(x,−8,8)/8 ⇒ |t| ≤ 1`，`e^t` 取 8 阶泰勒（截断相对误差 ~1e-6），
/// 再平方三次得 `e^(8t) = e^x`。增益本来就 clamp 到 [0.2, 5]，这个精度绰绰有余。
#[inline]
/// `e^y`（y ∈ [−16, 16]）—— `tanhf_poly` 用。与 Python `exp16_poly` / CUDA 同一串运算。
#[inline]
fn exp16_poly(y: f32) -> f32 {
    let t = y.clamp(-16.0, 16.0) * 0.0625f32;
    let mut p = 1.0f32 / 3628800.0f32;
    p = p * t + 1.0f32 / 362880.0f32;
    p = p * t + 1.0f32 / 40320.0f32;
    p = p * t + 1.0f32 / 5040.0f32;
    p = p * t + 1.0f32 / 720.0f32;
    p = p * t + 1.0f32 / 120.0f32;
    p = p * t + 1.0f32 / 24.0f32;
    p = p * t + 1.0f32 / 6.0f32;
    p = p * t + 0.5f32;
    p = p * t + 1.0f32;
    p = p * t + 1.0f32;
    let p2 = p * p;
    let p4 = p2 * p2;
    let p8 = p4 * p4;
    p8 * p8
}

/// `tanh(x) = sign(x)·(1 − 2/(1+e^{2|x|}))`——**三边共用**。
///
/// 原生 `tanh` 在 CUDA 与 CPU 上不是同一实现（16% 的输入差 1–2 ulp），
/// 她一写 `tanh` 项就会被踢出 GPU 通道。换成这条只由 abs/clamp/四则构成的式子。
#[inline]
fn tanhf_poly(x: f32) -> f32 {
    let a = x.abs();
    let e = exp16_poly(a * 2.0f32);
    let r = 1.0f32 - 2.0f32 / (e + 1.0f32);
    let s = if x > 0.0 {
        1.0f32
    } else if x < 0.0 {
        -1.0f32
    } else {
        0.0f32
    };
    s * r
}

fn expf_poly(x: f32) -> f32 {
    let t = x.clamp(-8.0, 8.0) * 0.125f32;
    let mut p = 1.0f32 / 40320.0f32;
    p = p * t + 1.0f32 / 5040.0f32;
    p = p * t + 1.0f32 / 720.0f32;
    p = p * t + 1.0f32 / 120.0f32;
    p = p * t + 1.0f32 / 24.0f32;
    p = p * t + 1.0f32 / 6.0f32;
    p = p * t + 0.5f32;
    p = p * t + 1.0f32;
    p = p * t + 1.0f32;
    let p2 = p * p;
    let p4 = p2 * p2;
    p4 * p4
}

/// `dst[i] = depth · sinf_poly(pi · v[i])`（标量版）。
///
/// 多井项在 B=1 上占一步的 ~16%（7.3 / 45 µs）。它是**逐元素、无依赖**的，
/// 只是 `sinf_poly` 太长、混在神经元循环里挡住了向量化。这里把它提成独立一遍，
/// 主循环里只剩一次查表 `c -= basin_buf[idx]`——**值与加法顺序都和原来一样**：
/// 原来算的是 `c − (depth·S)`，现在是 `c − basin_buf[idx]`，`basin_buf[idx] = depth·S`。
fn basin_fill_scalar(dst: &mut [f32], v: &[f32], depth: f32, pi: f32) {
    for (d, &x) in dst.iter_mut().zip(v.iter()) {
        *d = depth * sinf_poly(pi * x);
    }
}

/// 同上，AVX2 版。与标量版**逐位相同**：同一条多项式、同一串乘加顺序，
/// `round_ps(TO_NEAREST)` 对应 `round_ties_even`、`floor_ps` 对应 `floor`；
/// 全程先乘后加，**不用 FMA**。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn basin_fill_avx2(dst: &mut [f32], v: &[f32], depth: f32, pi: f32) {
    use std::arch::x86_64::*;
    let len = dst.len().min(v.len());
    let ivp = _mm256_set1_ps(SIN_INV_PI);
    let a = _mm256_set1_ps(SIN_PI_A);
    let bb = _mm256_set1_ps(SIN_PI_B);
    let c3 = _mm256_set1_ps(SIN_C3);
    let c5 = _mm256_set1_ps(SIN_C5);
    let c7 = _mm256_set1_ps(SIN_C7);
    let c9 = _mm256_set1_ps(SIN_C9);
    let one = _mm256_set1_ps(1.0f32);
    let two = _mm256_set1_ps(2.0f32);
    let half = _mm256_set1_ps(0.5f32);
    let dv = _mm256_set1_ps(depth);
    let piv = _mm256_set1_ps(pi);
    let mut i = 0usize;
    while i + 8 <= len {
        let x = _mm256_mul_ps(_mm256_loadu_ps(v.as_ptr().add(i)), piv);
        let k = _mm256_round_ps(_mm256_mul_ps(x, ivp), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        let r = _mm256_sub_ps(
            _mm256_sub_ps(x, _mm256_mul_ps(k, a)),
            _mm256_mul_ps(k, bb),
        );
        let r2 = _mm256_mul_ps(r, r);
        // p = 1 + r2*(c3 + r2*(c5 + r2*(c7 + r2*c9)))
        let mut t = _mm256_add_ps(c7, _mm256_mul_ps(r2, c9));
        t = _mm256_add_ps(c5, _mm256_mul_ps(r2, t));
        t = _mm256_add_ps(c3, _mm256_mul_ps(r2, t));
        let p = _mm256_add_ps(one, _mm256_mul_ps(r2, t));
        let sn = _mm256_mul_ps(r, p);
        // m = k − floor(k·0.5)·2（`rem_euclid(2)` 的等价、无 fmod 形式）
        let m = _mm256_sub_ps(k, _mm256_mul_ps(_mm256_floor_ps(_mm256_mul_ps(k, half)), two));
        let sgn = _mm256_sub_ps(one, _mm256_mul_ps(two, m));
        let out = _mm256_mul_ps(_mm256_mul_ps(sn, sgn), dv);
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), out);
        i += 8;
    }
    while i < len {
        *dst.get_unchecked_mut(i) = depth * sinf_poly(pi * *v.get_unchecked(i));
        i += 1;
    }
}

/// `dst[i] += src[i] * w`（逐元素）。
///
/// **为什么能保证逐位**：AVX2 版本用的是 `_mm256_mul_ps` **再** `_mm256_add_ps`，
/// 也就是每个元素只做一次乘、一次加、两次舍入——与标量 `dst[i] += src[i] * w`
/// **完全同序同舍入**。**绝不能用 FMA**（`_mm256_fmadd_ps` 会把乘加合成一次舍入，
/// 结果就不是逐位了）。
#[inline]
fn axpy_scalar(dst: &mut [f32], src: &[f32], w: f32) {
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d += *s * w;
    }
}

/// 会话启动时探一次 AVX2；之后按这个标志分发（`is_x86_feature_detected!`
/// 内部有缓存，但放在每步 49 次的热循环里还是白花）。
fn have_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// **`f_i` 的 EMA + 增益更新（AVX2）**。
///
/// 与标量版**逐位相同**：批内均值用**除法**（`acc / b`，不是 `acc * (1/b)`——
/// 后者在 b=7 上与 torch 的 `mean(0)` 差 1 ulp）；`expf_poly` 与标量版同一条多项式、
/// 同序乘加、不用 FMA；`clamp` 写成 max-then-min（与 `f32::clamp` 对非 NaN 相同）。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hist_gain_avx2(
    z: &[u8],
    f_i: &mut [f32],
    gain: &mut [f32],
    b: usize,
    n: usize,
    inv_b: f32,
    eta: f32,
    ft: f32,
    do_gain: bool,
) {
    use std::arch::x86_64::*;
    let bv = _mm256_set1_ps(inv_b);
    let c09 = _mm256_set1_ps(0.9f32);
    let c01 = _mm256_set1_ps(0.1f32);
    let mut i = 0usize;
    while i + 8 <= n {
        let mut acc = _mm256_setzero_ps();
        for bb in 0..b {
            let zb = _mm_loadl_epi64(z.as_ptr().add(bb * n + i) as *const __m128i);
            acc = _mm256_add_ps(acc, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(zb)));
        }
        let m = _mm256_div_ps(acc, bv);
        let f = _mm256_loadu_ps(f_i.as_ptr().add(i));
        let nf = _mm256_add_ps(_mm256_mul_ps(c09, f), _mm256_mul_ps(c01, m));
        _mm256_storeu_ps(f_i.as_mut_ptr().add(i), nf);
        i += 8;
    }
    while i < n {
        let mut acc = 0.0f32;
        for bb in 0..b {
            acc += *z.get_unchecked(bb * n + i) as f32;
        }
        *f_i.get_unchecked_mut(i) = 0.9f32 * *f_i.get_unchecked(i) + 0.1f32 * (acc / inv_b);
        i += 1;
    }
    if !do_gain {
        return;
    }
    let etav = _mm256_set1_ps(eta);
    let ftv = _mm256_set1_ps(ft);
    let neg8 = _mm256_set1_ps(-8.0f32);
    let pos8 = _mm256_set1_ps(8.0f32);
    let c125 = _mm256_set1_ps(0.125f32);
    let one = _mm256_set1_ps(1.0f32);
    let c02 = _mm256_set1_ps(0.2f32);
    let c50 = _mm256_set1_ps(5.0f32);
    let co = [
        _mm256_set1_ps(1.0f32 / 40320.0f32),
        _mm256_set1_ps(1.0f32 / 5040.0f32),
        _mm256_set1_ps(1.0f32 / 720.0f32),
        _mm256_set1_ps(1.0f32 / 120.0f32),
        _mm256_set1_ps(1.0f32 / 24.0f32),
        _mm256_set1_ps(1.0f32 / 6.0f32),
        _mm256_set1_ps(0.5f32),
        one,
        one,
    ];
    let mut i = 0usize;
    while i + 8 <= n {
        let f = _mm256_loadu_ps(f_i.as_ptr().add(i));
        let x = _mm256_mul_ps(etav, _mm256_sub_ps(ftv, f));
        let t = _mm256_mul_ps(
            _mm256_min_ps(_mm256_max_ps(x, neg8), pos8),
            c125,
        );
        let mut p = co[0];
        for c in co.iter().skip(1) {
            p = _mm256_add_ps(_mm256_mul_ps(p, t), *c);
        }
        let p2 = _mm256_mul_ps(p, p);
        let p4 = _mm256_mul_ps(p2, p2);
        let p8 = _mm256_mul_ps(p4, p4);
        let g = _mm256_loadu_ps(gain.as_ptr().add(i));
        let ng = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(g, p8), c02), c50);
        _mm256_storeu_ps(gain.as_mut_ptr().add(i), ng);
        i += 8;
    }
    while i < n {
        let fi = *f_i.get_unchecked(i);
        *gain.get_unchecked_mut(i) =
            (*gain.get_unchecked(i) * expf_poly(eta * (ft - fi))).clamp(0.2, 5.0);
        i += 1;
    }
}

/// **胶质的慢 EMA + 乘性因子（AVX2，`target > 0` 那一支）**。
/// 与标量版逐位相同：`g += (z − g)/τ`、`ratio = (g/target).clamp(0,20)`、
/// `fac = (1 − κ·(ratio − 1)).clamp(0.05, 2)`。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn glia_avx2(
    g_slow: &mut [f32],
    gfac: &mut [f32],
    zf: &[f32],
    tau: f32,
    kappa: f32,
    target: f32,
    n: usize,
) {
    use std::arch::x86_64::*;
    let tv = _mm256_set1_ps(tau);
    let kv = _mm256_set1_ps(kappa);
    let gv = _mm256_set1_ps(target);
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0f32);
    let c20 = _mm256_set1_ps(20.0f32);
    let lo = _mm256_set1_ps(0.05f32);
    let hi = _mm256_set1_ps(2.0f32);
    let mut i = 0usize;
    while i + 8 <= n {
        let g = _mm256_loadu_ps(g_slow.as_ptr().add(i));
        let d = _mm256_div_ps(_mm256_sub_ps(_mm256_loadu_ps(zf.as_ptr().add(i)), g), tv);
        let ng = _mm256_add_ps(g, d);
        _mm256_storeu_ps(g_slow.as_mut_ptr().add(i), ng);
        let ratio = _mm256_min_ps(_mm256_max_ps(_mm256_div_ps(ng, gv), zero), c20);
        let fac = _mm256_min_ps(
            _mm256_max_ps(
                _mm256_sub_ps(one, _mm256_mul_ps(kv, _mm256_sub_ps(ratio, one))),
                lo,
            ),
            hi,
        );
        _mm256_storeu_ps(gfac.as_mut_ptr().add(i), fac);
        i += 8;
    }
    while i < n {
        let g = *g_slow.get_unchecked(i);
        let ng = g + (*zf.get_unchecked(i) - g) / tau;
        *g_slow.get_unchecked_mut(i) = ng;
        let ratio = (ng / target).clamp(0.0, 20.0);
        *gfac.get_unchecked_mut(i) = (1.0f32 - kappa * (ratio - 1.0)).clamp(0.05, 2.0);
        i += 1;
    }
}

/// 胶质的慢 EMA + 乘性因子（**并行路径**，`B>1` 或非 x86 时用）。
/// 逐元素、无共享 ⇒ 并行不改数值。
#[allow(clippy::too_many_arguments)]
fn glia_par(
    g_slow: &mut [f32],
    gfac: &mut [f32],
    zf: &[f32],
    tau: f32,
    kappa: f32,
    target: f32,
    len: usize,
    cs: usize,
) {
    g_slow[..len]
        .par_chunks_mut(cs)
        .zip(gfac[..len].par_chunks_mut(cs))
        .enumerate()
        .for_each(|(ci, (gs, gf))| {
            let idx0 = ci * cs;
            for (li, g) in gs.iter_mut().enumerate() {
                let j = idx0 + li;
                *g += (zf[j] - *g) / tau;
                let gi = *g;
                gf[li] = if target > 0.0 {
                    let ratio = (gi / target).clamp(0.0, 20.0);
                    (1.0 - kappa * (ratio - 1.0)).clamp(0.05, 2.0)
                } else {
                    (1.0 - kappa * gi.clamp(0.0, 1.0)).clamp(0.05, 2.0)
                };
            }
        });
}

/// 标量孪生（`hist_gain_avx2` 的对照，也用于非 x86 平台）。
#[allow(clippy::too_many_arguments)]
fn hist_gain_scalar(
    z: &[u8],
    f_i: &mut [f32],
    gain: &mut [f32],
    b: usize,
    n: usize,
    inv_b: f32,
    eta: f32,
    ft: f32,
    do_gain: bool,
) {
    for i in 0..n {
        let mut acc = 0.0f32;
        for bb in 0..b {
            acc += z[bb * n + i] as f32;
        }
        f_i[i] = 0.9f32 * f_i[i] + 0.1f32 * (acc / inv_b);
    }
    if do_gain {
        for i in 0..n {
            gain[i] = (gain[i] * expf_poly(eta * (ft - f_i[i]))).clamp(0.2, 5.0);
        }
    }
}

/// 把一整张图按环面补一圈（`plen = side + 2r`）：`plane[(y+r)*plen + (x+r)] = zf[y*side+x]`。
///
/// **为什么按整张图补而不是按输出行补**：原来是「每输出行 × 每个 ky 各补一条」——
/// 32 行 × 7 = 224 次，每次 3 段 `copy_from_slice`，光调用开销就吃掉卷积的全部时间
/// （实测卷积 5.06 µs，其中绝大多数是这个）。整张图只补一次（38×38 = 1444 个元素）。
fn conv_plane_fill(plane: &mut [f32], zf: &[f32], base: usize, side: usize, r: usize) {
    let plen = side + 2 * r;
    for y in 0..plen {
        let sy = (y + side - r) % side;
        let srow = base + sy * side;
        let p = &mut plane[y * plen..y * plen + plen];
        p[..r].copy_from_slice(&zf[srow + side - r..srow + side]);
        p[r..r + side].copy_from_slice(&zf[srow..srow + side]);
        p[r + side..].copy_from_slice(&zf[srow..srow + r]);
    }
}

/// 一张已补边的图上的整行卷积（**AVX2**）。
///
/// 输出 `(yy,xx)` 在抽头 `(ky,kx)` 上的源是原图 `(yy+ky−r, xx+kx−r)`，
/// 在补边图里就是 `plane[(yy+ky)*plen + (xx+kx)]` —— **连续**。
/// 每个 8 宽输出块在寄存器里累加 49 个抽头、最后写一次；
/// 抽头顺序仍是 ky 主 kx 次、累加器从 0 起 ⇒ 与标量版逐位相同。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn conv_row_plane_avx2(
    dst: &mut [f32],
    plane: &[f32],
    side: usize,
    k2: usize,
    r: usize,
    k: &[f32],
) {
    use std::arch::x86_64::*;
    let plen = side + 2 * r;
    // **抽头外提 + 每行 4 个累加器**：原来每个 8 宽块都要重算 49 次 `set1(w)`；
    // 把抽头放到外层之后，一次广播喂 4 个块（side=32 时整行在寄存器里）。
    // 每个输出元素看到的抽头顺序仍是 ky 主 kx 次、累加器从 0 起 ⇒ 逐位不变。
    let nb = side / 8;
    let wide = side % 8 == 0 && nb <= 4;
    for yy in 0..side {
        let drow = yy * side;
        if wide {
            let mut a = [_mm256_setzero_ps(); 4];
            for ky in 0..k2 {
                let prow = plane.as_ptr().add((yy + ky) * plen);
                for kx in 0..k2 {
                    let w = _mm256_set1_ps(*k.get_unchecked(ky * k2 + kx));
                    for b in 0..nb {
                        let x0 = b * 8 + kx;
                        a[b] = _mm256_add_ps(
                            a[b],
                            _mm256_mul_ps(_mm256_loadu_ps(prow.add(x0)), w),
                        );
                    }
                }
            }
            for b in 0..nb {
                _mm256_storeu_ps(dst.as_mut_ptr().add(drow + b * 8), a[b]);
            }
            continue;
        }
        let mut xx0 = 0usize;
        while xx0 + 8 <= side {
            let mut acc = _mm256_setzero_ps();
            for ky in 0..k2 {
                let p = plane.as_ptr().add((yy + ky) * plen + xx0);
                for kx in 0..k2 {
                    let w = _mm256_set1_ps(*k.get_unchecked(ky * k2 + kx));
                    acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(p.add(kx)), w));
                }
            }
            _mm256_storeu_ps(dst.as_mut_ptr().add(drow + xx0), acc);
            xx0 += 8;
        }
        while xx0 < side {
            let mut a = 0.0f32;
            for ky in 0..k2 {
                for kx in 0..k2 {
                    a += *plane.get_unchecked((yy + ky) * plen + xx0 + kx) * *k.get_unchecked(ky * k2 + kx);
                }
            }
            *dst.get_unchecked_mut(drow + xx0) = a;
            xx0 += 1;
        }
    }
}

/// 递推输入 `rec[i] = Σ_j wrec[j][i] · zf[pre[j][i]]`（AVX2，**8 个神经元一组**）。
///
/// 每组的 8 条 lane 各自按 `j = 0..fan` 的顺序累加 ⇒ **逐位不变**（与标量的
/// `acc = 0; for j { acc += w·z }` 同序）。源址是 gather，AVX2 的 `_mm256_i32gather_ps`
/// 比 8 次标量加载还慢，所以这里**用标量加载拼一个向量**再从栈上读回来。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rec_row_avx2(
    src: &[f32],
    wrec_t: &[f32],
    pre_t: &[u32],
    base: usize,
    i0: usize,
    len: usize,
    n: usize,
    fan: usize,
    dst: &mut [f32],
) {
    use std::arch::x86_64::*;
    let mut off = 0usize;
    while off + 8 <= len {
        let i = i0 + off;
        let mut acc = _mm256_setzero_ps();
        for j in 0..fan {
            // 硬件 gather（`vgatherdps`）：一次取 8 个源值。
            // 索引是 `pre_t` 里的神经元号（< n，非负）⇒ i32 安全。
            let pj = pre_t.as_ptr().add(j * n + i) as *const __m256i;
            let zv = _mm256_i32gather_ps(src.as_ptr().add(base), _mm256_loadu_si256(pj), 4);
            let wv = _mm256_loadu_ps(wrec_t.as_ptr().add(j * n + i));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(wv, zv));
        }
        _mm256_storeu_ps(dst.as_mut_ptr().add(off), acc);
        off += 8;
    }
    while off < len {
        let i = i0 + off;
        let mut a = 0.0f32;
        for j in 0..fan {
            a += *wrec_t.get_unchecked(j * n + i) * *src.get_unchecked(base + *pre_t.get_unchecked(j * n + i) as usize);
        }
        *dst.get_unchecked_mut(off) = a;
        off += 1;
    }
}

/// 标量孪生（`rec_row_avx2` 的对照）。
#[allow(clippy::too_many_arguments)]
fn rec_scalar(
    src: &[f32],
    wrec_t: &[f32],
    pre_t: &[u32],
    base: usize,
    i0: usize,
    len: usize,
    n: usize,
    fan: usize,
    dst: &mut [f32],
) {
    for off in 0..len {
        let i = i0 + off;
        let mut a = 0.0f32;
        for j in 0..fan {
            a += wrec_t[j * n + i] * src[base + pre_t[j * n + i] as usize];
        }
        dst[off] = a;
    }
}

/// `dst[i] = src[i] as f32`（`u8 → f32`，AVX2 8 宽）。转换是精确的 ⇒ 逐位不变。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn zf_copy_avx2(src: &[u8], dst: &mut [f32], n: usize) {
    use std::arch::x86_64::*;
    let mut i = 0usize;
    while i + 8 <= n {
        let b = _mm_loadl_epi64(src.as_ptr().add(i) as *const __m128i);
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b)));
        i += 8;
    }
    while i < n {
        *dst.get_unchecked_mut(i) = *src.get_unchecked(i) as f32;
        i += 1;
    }
}

/// 神经元循环的一行参数（`Copy`，避免长参数表）。
#[derive(Clone, Copy)]
struct RowP {
    is_in: bool,
    gain_spont: bool,
    scope_pool: bool,
    s_field: f32,
    s_local: f32,
    phi_g: f32,
    gf32: f32,
    rr: f32,
    rho: f32,
    reset: f32,
    theta: f32,
    g_inh: f32,
    pfat: f32,
    pcross: f32,
    pown: f32,
    liq_k: f32,
    liq_t: f32,
    conv_on: bool,
    conv_gain: f32,
    basin_on: bool,
    noise_on: bool,
    noise_sigma: f32,
    n_slow: usize,
    slow_bias: f32,
    fsum: f32,
    pmean: f32,
}

/// 把 `pid` 的**分段常量结构**压成 run 表（`(start, end, pool_k)` 三元组展平）。
///
/// 神经元循环里每元素要按池号查 6 张表；AVX2 的 gather 比标量查表还慢，
/// 所以先让内层「没有池号」——按 run 推进，run 内池号是常量。
/// 在 `n_slow` 处也要断开（慢层偏置按 `i < n_slow` 取值，断开后 run 内是常量）。
fn build_runs(pid: &[u32], n_slow: usize) -> Vec<u32> {
    let n = pid.len();
    let mut out: Vec<u32> = Vec::new();
    if n == 0 {
        return out;
    }
    let mut s = 0usize;
    let mut cur = pid[0];
    for i in 1..=n {
        let boundary = i == n || pid[i] != cur || (n_slow > 0 && s < n_slow && i == n_slow);
        if boundary {
            out.push(s as u32);
            out.push(i as u32);
            out.push(cur);
            s = i;
            if i < n {
                cur = pid[i];
            }
        }
    }
    out
}

/// 一行的神经元更新（**AVX2 快路**）。
///
/// 与逐元素标量版**逐位相同**：同一条算式、同一串乘加顺序；全程先乘后加、不用 FMA；
/// `(nv-theta)/theta > 0` 用 `_CMP_GT_OQ`（NaN 时为假，与标量一致）。
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn neuron_row_avx2(
    vv: &mut [f32],
    rc: &mut [f32],
    zz: &mut [u8],
    wrow: &[f32],
    gain: &[f32],
    leak: &[f32],
    pace: &[f32],
    rec_e: &[f32],
    cur_e: &[f32],
    basin_e: &[f32],
    conv_e: &[f32],
    zf_e: &[f32],
    noise_e: &[f32],
    phk_bb: &[f32],
    fat_bb: &[f32],
    runs: &[u32],
    p: &RowP,
) {
    use std::arch::x86_64::*;
    let nk = phk_bb.len().min(16);
    let mut th = [0.0f32; 16];
    let mut tf = [0.0f32; 16];
    let mut tc = [0.0f32; 16];
    let mut to = [0.0f32; 16];
    let mut sc = [1.0f32; 16];
    let mut fl = [0.0f32; 16];
    for k in 0..nk {
        fl[k] = if p.scope_pool { phk_bb[k] } else { p.phi_g };
        if p.g_inh != 0.0 {
            th[k] = p.g_inh * (phk_bb[k] - p.pmean);
        }
        if p.pfat > 0.0 {
            tf[k] = p.pfat * fat_bb[k];
        }
        if p.pcross > 0.0 {
            tc[k] = p.pcross * (p.fsum - fat_bb[k]);
        }
        if p.pown > 0.0 {
            to[k] = p.pown * phk_bb[k];
        }
        if p.liq_k != 0.0 {
            let tgt = if p.liq_t != 0.0 { p.liq_t } else { 1e-6 };
            // **必须先除后乘**：`run_spont` 写的是 `ratio = (phk - tgt)/tgt` 再
            // `1 - kappa*ratio`；原来这里写成 `kappa*(phk-tgt)/tgt`（先乘后除），
            // 与通用路径差 1 ulp ⇒ **同一条内核会因为走哪条路径给出不同的数**。
            // 2026-11-28 由 GPU 对拍（`liquid` 用例：v 有 56/1024 差 1 ulp）发现。
            let ratio = (phk_bb[k] - tgt) / tgt;
            sc[k] = (1.0f32 - p.liq_k * ratio).clamp(0.5, 2.0);
        }
    }
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0f32);
    let thv = _mm256_set1_ps(p.theta);
    let resv = _mm256_set1_ps(p.reset);
    let rrv = _mm256_set1_ps(p.rr);
    let rhov = _mm256_set1_ps(p.rho);
    let c999 = _mm256_set1_ps(0.999f32);
    let cgh = _mm256_set1_ps(p.conv_gain);
    let sigv = _mm256_set1_ps(p.noise_sigma);
    let mut ri = 0usize;
    while ri + 2 < runs.len() {
        let s0 = *runs.get_unchecked(ri) as usize;
        let s1 = *runs.get_unchecked(ri + 1) as usize;
        let k = *runs.get_unchecked(ri + 2) as usize;
        ri += 3;
        let fld = *fl.get_unchecked(k);
        let sbs = if p.n_slow > 0 && s0 < p.n_slow {
            p.slow_bias
        } else {
            0.0f32
        };
        let sfi = _mm256_set1_ps(p.s_field * fld);
        let sli = _mm256_set1_ps(p.s_local * p.phi_g);
        let sbi = _mm256_set1_ps(sbs);
        let sfs = if p.is_in {
            sfi
        } else {
            _mm256_set1_ps(p.gf32 * fld)
        };
        let thk = _mm256_set1_ps(*th.get_unchecked(k));
        let tfk = _mm256_set1_ps(*tf.get_unchecked(k));
        let tck = _mm256_set1_ps(*tc.get_unchecked(k));
        let tok = _mm256_set1_ps(*to.get_unchecked(k));
        let sck = _mm256_set1_ps(*sc.get_unchecked(k));
        let mut i = s0;
        while i + 8 <= s1 {
            let wv = _mm256_loadu_ps(wrow.as_ptr().add(i));
            let gv = _mm256_loadu_ps(gain.as_ptr().add(i));
            let mut c = if p.is_in {
                let t = _mm256_sub_ps(_mm256_mul_ps(wv, gv), sfi);
                _mm256_add_ps(_mm256_sub_ps(t, sli), sbi)
            } else {
                let pv = _mm256_loadu_ps(pace.as_ptr().add(i));
                let t = _mm256_add_ps(_mm256_sub_ps(_mm256_sub_ps(pv, sfs), sli), sbi);
                if p.gain_spont {
                    _mm256_mul_ps(t, gv)
                } else {
                    t
                }
            };
            if p.g_inh != 0.0 {
                c = _mm256_add_ps(c, thk);
            }
            if p.pfat > 0.0 {
                c = _mm256_sub_ps(c, tfk);
            }
            if p.pcross > 0.0 {
                c = _mm256_sub_ps(c, tck);
            }
            if p.pown > 0.0 {
                c = _mm256_sub_ps(c, tok);
            }
            if !cur_e.is_empty() {
                c = _mm256_add_ps(c, _mm256_loadu_ps(cur_e.as_ptr().add(i)));
            }
            if p.basin_on {
                c = _mm256_sub_ps(c, _mm256_loadu_ps(basin_e.as_ptr().add(i)));
            }
            if p.conv_on {
                let d = _mm256_sub_ps(
                    _mm256_loadu_ps(zf_e.as_ptr().add(i)),
                    _mm256_loadu_ps(conv_e.as_ptr().add(i)),
                );
                c = _mm256_add_ps(c, _mm256_mul_ps(cgh, d));
            }
            let lk = if p.liq_k != 0.0 {
                _mm256_min_ps(
                    _mm256_mul_ps(_mm256_loadu_ps(leak.as_ptr().add(i)), sck),
                    c999,
                )
            } else {
                _mm256_loadu_ps(leak.as_ptr().add(i))
            };
            let zb = _mm_loadl_epi64(zz.as_ptr().add(i) as *const __m128i);
            let zi = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(zb));
            let mut nv = _mm256_add_ps(_mm256_mul_ps(lk, _mm256_loadu_ps(vv.as_ptr().add(i))), c);
            nv = _mm256_add_ps(nv, _mm256_loadu_ps(rec_e.as_ptr().add(i)));
            nv = _mm256_sub_ps(nv, _mm256_mul_ps(zi, resv));
            if p.noise_on {
                nv = _mm256_add_ps(
                    nv,
                    _mm256_mul_ps(sigv, _mm256_loadu_ps(noise_e.as_ptr().add(i))),
                );
            }
            let dd = _mm256_div_ps(_mm256_sub_ps(nv, thv), thv);
            let fresh = _mm256_and_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(dd, zero), one);
            let rcv = _mm256_loadu_ps(rc.as_ptr().add(i));
            let nz = _mm256_blendv_ps(fresh, zero, _mm256_cmp_ps::<_CMP_GT_OQ>(rcv, zero));
            let rcn = _mm256_min_ps(
                _mm256_max_ps(
                    _mm256_sub_ps(_mm256_add_ps(rcv, _mm256_mul_ps(rrv, nz)), rhov),
                    zero,
                ),
                rrv,
            );
            _mm256_storeu_ps(rc.as_mut_ptr().add(i), rcn);
            _mm256_storeu_ps(vv.as_mut_ptr().add(i), nv);
            // nz 已经是 0.0/1.0：转 i32 → 收成 i16 → 再收成 u8，一条 SIMD 链写完 8 字节
            // （原来是 8 次移位 + 8 次字节存，占这一步 ~0.5 µs）
            let iv = _mm256_cvttps_epi32(nz);
            let p16 = _mm_packs_epi32(
                _mm256_castsi256_si128(iv),
                _mm256_extracti128_si256(iv, 1),
            );
            let p8 = _mm_packus_epi16(p16, p16);
            _mm_storel_epi64(zz.as_mut_ptr().add(i) as *mut __m128i, p8);
            i += 8;
        }
        while i < s1 {
            let c0 = if p.is_in {
                *wrow.get_unchecked(i) * *gain.get_unchecked(i)
            } else {
                *pace.get_unchecked(i)
            };
            let mut c = if p.is_in {
                c0 - p.s_field * fld - p.s_local * p.phi_g + sbs
            } else {
                let b0 = c0 - p.gf32 * fld - p.s_local * p.phi_g + sbs;
                if p.gain_spont {
                    b0 * *gain.get_unchecked(i)
                } else {
                    b0
                }
            };
            if p.g_inh != 0.0 {
                c += *th.get_unchecked(k);
            }
            if p.pfat > 0.0 {
                c -= *tf.get_unchecked(k);
            }
            if p.pcross > 0.0 {
                c -= *tc.get_unchecked(k);
            }
            if p.pown > 0.0 {
                c -= *to.get_unchecked(k);
            }
            if !cur_e.is_empty() {
                c += *cur_e.get_unchecked(i);
            }
            if p.basin_on {
                c -= *basin_e.get_unchecked(i);
            }
            if p.conv_on {
                c += p.conv_gain * (*zf_e.get_unchecked(i) - *conv_e.get_unchecked(i));
            }
            let lk = if p.liq_k != 0.0 {
                (*leak.get_unchecked(i) * *sc.get_unchecked(k)).min(0.999)
            } else {
                *leak.get_unchecked(i)
            };
            let mut nv = lk * *vv.get_unchecked(i) + c;
            nv += *rec_e.get_unchecked(i);
            nv -= *zz.get_unchecked(i) as f32 * p.reset;
            if p.noise_on {
                nv += p.noise_sigma * *noise_e.get_unchecked(i);
            }
            let fresh = if (nv - p.theta) / p.theta > 0.0f32 {
                1.0f32
            } else {
                0.0f32
            };
            let rcx = *rc.get_unchecked(i);
            let nz = if rcx > 0.0f32 { 0.0f32 } else { fresh };
            *rc.get_unchecked_mut(i) = (rcx + p.rr * nz - p.rho).clamp(0.0, p.rr);
            *vv.get_unchecked_mut(i) = nv;
            *zz.get_unchecked_mut(i) = if nz != 0.0 { 1 } else { 0 };
            i += 1;
        }
    }
}

/// 一整行的环面卷积（**标量孪生版**，与 `conv_row_avx2` 逐位同序）。
///
/// `dst[yy*side+xx] = Σ_{ky,kx} padded(yy+ky-r, xx+kx-r) · k[ky][kx]`
/// 累加序：ky 主、kx 次——与 `run_spont` 的行主序一致。
fn conv_row_scalar(
    dst: &mut [f32],
    zf: &[f32],
    base: usize,
    side: usize,
    k2: usize,
    r: usize,
    ix: &[usize],
    k: &[f32],
) {
    for x in dst.iter_mut() {
        *x = 0.0;
    }
    for ky in 0..k2 {
        for kx in 0..k2 {
            let w = k[ky * k2 + kx];
            for yy in 0..side {
                let srow = base + ix[ky * side + yy] * side;
                let drow = yy * side;
                if kx >= r {
                    let d = kx - r;
                    let split = side - d;
                    axpy_scalar(&mut dst[drow..drow + split], &zf[srow + d..], w);
                    axpy_scalar(&mut dst[drow + split..drow + side], &zf[srow..side - d + srow], w);
                } else {
                    let d = r - kx;
                    axpy_scalar(&mut dst[drow..drow + d], &zf[srow + side - d..srow + side], w);
                    axpy_scalar(&mut dst[drow + d..drow + side], &zf[srow..], w);
                }
            }
        }
    }
}

/// 同上，AVX2 版。**整行一个函数**是为了让内层能内联：
/// `#[target_feature]` 的函数不能被没有该 feature 的调用方内联，
/// 早先把 `axpy` 单独标 feature 时，每次调用都跨不过那道边界，
/// 短段（回绕那 3 个元素）光调用开销就吃掉大半。

fn sinf_poly(t: f32) -> f32 {
    let k = (t * SIN_INV_PI).round_ties_even();
    let r = t - k * SIN_PI_A - k * SIN_PI_B;
    let r2 = r * r;
    let p = 1.0f32 + r2 * (SIN_C3 + r2 * (SIN_C5 + r2 * (SIN_C7 + r2 * SIN_C9)));
    let s = r * p;
    // `k` 是 `round_ties_even` 的结果 ⇒ **整数值**。`k.rem_euclid(2.0)` 对整数 `k`
    // 等价于 `k − 2·floor(k/2)`（结果同为 0 或 1，含负数），但前者要调 `fmodf`：
    // 实测多井项在 B=1 上占**一步的 35%（17.8 / 50.2 µs）**，主要就是它。
    // 三个运算（×0.5、floor、×2、减）对 |k| ≤ 2²⁴ 都是精确的 ⇒ **逐位不变**。
    let m = k - (k * 0.5f32).floor() * 2.0f32;
    s * (1.0f32 - 2.0f32 * m)
}


/// 她的**表达式律**：定长字节码的小栈机（2026-11-30）。
/// 指令编号与 `scripts/law_bytecode.py` 一一对应。
/// 依赖 `t` 的式子**不放行**（`Program::rust_ready()` 在主机侧就挡住了）——Rust 内核
/// 分段跑、`t` 每段从 0 起，没有相位内偏移就没法与 `run_spont` 对上。
fn law_eval(code: &[u32], cs: &[f32], av: f32, acur: f32, az: f32) -> f32 {
    let mut st = [0.0f32; 16];
    let mut sp: usize = 0;
    let mut pc: usize = 0;
    loop {
        let c = code[pc];
        pc += 1;
        let op = (c & 0xFF) as usize;
        let arg = (c >> 8) as usize;
        match op {
            0 => {
                st[sp] = cs[arg];
                sp += 1;
            }
            1 => {
                st[sp] = match arg {
                    0 => av,
                    1 | 2 => acur,
                    3 => az,
                    5 => 0.5,
                    6 => 1.0,
                    _ => 0.0,
                };
                sp += 1;
            }
            23 => {
                st[sp] = 0.0; // PUSH_S：`rust_ready()` 已排除标量槽
                sp += 1;
            }
            2 => {
                sp -= 1;
                st[sp - 1] += st[sp];
            }
            3 => {
                sp -= 1;
                st[sp - 1] -= st[sp];
            }
            4 => {
                sp -= 1;
                st[sp - 1] *= st[sp];
            }
            5 => {
                sp -= 1;
                st[sp - 1] /= st[sp];
            }
            6 => {
                let b = st[sp - 1];
                let a = st[sp - 2];
                sp -= 1;
                st[sp - 1] = a.powf(b);
            }
            7 => {
                let b = st[sp - 1];
                let a = st[sp - 2];
                sp -= 1;
                let mut m = a % b;
                if m != 0.0 && ((b < 0.0) != (m < 0.0)) {
                    m += b;
                }
                st[sp - 1] = m;
            }
            8 => st[sp - 1] = -st[sp - 1],
            9 | 10 | 11 | 12 | 13 | 14 => {
                let b = st[sp - 1];
                let a = st[sp - 2];
                sp -= 1;
                let r = match op {
                    9 => a == b,
                    10 => a != b,
                    11 => a < b,
                    12 => a <= b,
                    13 => a > b,
                    _ => a >= b,
                };
                st[sp - 1] = if r { 1.0 } else { 0.0 };
            }
            15 => {
                let b = st[sp - 1];
                let a = st[sp - 2];
                sp -= 1;
                st[sp - 1] = if a != 0.0 && b != 0.0 { 1.0 } else { 0.0 };
            }
            16 => {
                let b = st[sp - 1];
                let a = st[sp - 2];
                sp -= 1;
                st[sp - 1] = if a != 0.0 || b != 0.0 { 1.0 } else { 0.0 };
            }
            17 => {
                let no = st[sp - 1];
                let yes = st[sp - 2];
                let cd = st[sp - 3];
                sp -= 2;
                st[sp - 1] = if cd != 0.0 { yes } else { no };
            }
            18 => {
                let fid = arg >> 8;
                let na = arg & 0xFF;
                let r = if na == 1 {
                    let x = st[sp - 1];
                    match fid {
                        0 => tanhf_poly(x),
                        1 => x.abs(),
                        2 => {
                            if x < 0.0 {
                                0.0
                            } else {
                                x
                            }
                        }
                        3 => 1.0 / (1.0 + (-x).exp()),
                        4 => x.exp(),
                        _ => {
                            let hi = if x > 0.0 { 1.0 } else { 0.0 };
                            let lo = if x < 0.0 { 1.0 } else { 0.0 };
                            hi - lo
                        }
                    }
                } else if na == 2 {
                    let b = st[sp - 1];
                    let a = st[sp - 2];
                    if fid == 7 {
                        if a.is_nan() {
                            a
                        } else if a < b {
                            a
                        } else {
                            b
                        }
                    } else if a.is_nan() {
                        a
                    } else if a < b {
                        b
                    } else {
                        a
                    }
                } else {
                    let hi = st[sp - 1];
                    let lo = st[sp - 2];
                    let x = st[sp - 3];
                    let q = if x < lo { lo } else { x };
                    if q > hi {
                        hi
                    } else {
                        q
                    }
                };
                sp -= na;
                st[sp] = r;
                sp += 1;
            }
            24 => {
                let a = st[sp - 1];
                sp -= 1;
                let e = cs[arg];
                let r = if e == 2.0 {
                    a * a
                } else if e == 3.0 {
                    a * a * a
                } else if e == 0.5 {
                    a.sqrt()
                } else if e == -0.5 {
                    1.0 / a.sqrt()
                } else if e == -1.0 {
                    1.0 / a
                } else if e == -2.0 {
                    1.0 / (a * a)
                } else {
                    a.powf(e)
                };
                st[sp] = r;
                sp += 1;
            }
            19 => {} // B2F：布尔在栈上本来就是 0/1
            21 => {
                sp -= 1;
                if st[sp] == 0.0 {
                    pc = arg;
                }
            }
            22 => pc = arg,
            _ => return st[sp - 1], // HALT
        }
    }
}

fn rd_u32(a: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(a[o..o + 4].try_into().unwrap())
}
fn rd_f32(a: &[u8], o: usize) -> f32 {
    f32::from_le_bytes(a[o..o + 4].try_into().unwrap())
}
fn rd_f64(a: &[u8], o: usize) -> f64 {
    f64::from_le_bytes(a[o..o + 8].try_into().unwrap())
}
fn rv_f32(a: &[u8], o: usize, n: usize) -> Vec<f32> {
    (0..n).map(|i| rd_f32(a, o + i * 4)).collect()
}
fn rv_u32(a: &[u8], o: usize, n: usize) -> Vec<u32> {
    (0..n).map(|i| rd_u32(a, o + i * 4)).collect()
}

struct Session {
    n: usize,
    b: usize,
    bn: usize,
    fan: usize,
    gf: f64,
    f_target: f64,
    theta: f32,
    reset: f32,
    rr: f32,
    rho: f32,
    decay: f32,
    tgain: f32,
    fat_rho: f32,
    om_fat: f32,
    pown: f32,
    pfat: f32,
    pcross: f32,
    glocal: f64,
    f_run: f64,
    scope_pool: bool,
    ref_mode: u32,
    gain_spont: bool,
    /// **逐神经元的发放慢 EMA**（v18）：原来在 Python 里每步用 torch 算一次，
    /// 一步 6 个 torch 调用、B=1 上摊到 ~31 µs。算式只有「乘 0.9、加 0.1×批均值」，
    /// 搬进内核后**逐位不变**（批均值用 `sum/b`，实测与 torch 的 `mean(0)` 逐位相同；
    /// 注意不能写 `sum*(1/b)`——b=7 时两者不同）。
    f_i: Vec<f32>,
    /// **v19**：增益的更新内率（`eta_hist`）。搬进内核后增益每 4 步在这里更新一次，
    /// Python 每段只看结果 ⇒ `SEG` 可以拉长而**动力学不变**。
    eta_hist: f32,
    /// **`pid` 的分段常量结构**（v20）：`(start, end, pool_k)` 三元组展平，
    /// 让神经元循环内层不必按池号查表（AVX2 的 gather 比标量查表还慢）。
    runs: Vec<u32>,
    /// 相位内的步计数（增益每 4 步一次；输入期与自发期的守卫不同）
    t_in: usize,
    t_sp: usize,
    nidx_k: usize,
    leak: Vec<f32>,
    pace: Vec<f32>,
    w_in: Vec<f32>,
    pid: Vec<u32>,
    nk: usize,
    recip: Vec<f32>,
    nidx: Vec<u32>,
    pre_t: Vec<u32>,
    wrec_t: Vec<f32>,
    gain: Vec<f32>,
    v: Vec<f32>,
    refc: Vec<f32>,
    z: Vec<u8>,
    thr: Vec<f32>,
    fat: Vec<f32>,
    // **v5：胶质与噪声**（2026-11-28）
    noise_sigma: f32,
    glia_gain: f32,
    glia_target: f32,
    glia_tau: f32,
    glia_mode: u32,
    g_slow: Vec<f32>,
    // **v6：卷积场**
    conv_gain: f32,
    conv_r: usize,
    conv_k: Vec<f32>,
    conv_sm: Vec<f32>,
    // **v7：多井**
    basin_depth: f32,
    basin_pi: f32,
    // **v9：外置驱动**
    cur_add: Vec<f32>,
    // **v12：慢层**
    n_slow: usize,
    slow_bias: f32,
    // **v13：全局抑制**
    g_inh: f32,
    // **v16：按池 τ**
    liquid_kappa: f32,
    liquid_target: f32,
    // **v23：她的更新律**（2026-11-30）：law_n == 0 时整段不执行
    law_n: usize,
    law_ty: [u32; 8],
    law_co: [f32; 8],
    law_code: Vec<u32>,
    law_consts: Vec<f32>,
    // **v10：复值引擎**
    complex_on: bool,
    cwx: Vec<f32>,
    swx: Vec<f32>,
    w: Vec<f32>,
    px: Vec<f32>,
    py: Vec<f32>,
    rec_y: Vec<f32>,
    // 复用缓冲：避免每步分配
    gfac: Vec<f32>,
    pmean: Vec<f32>,
    rec: Vec<f32>,
    psum: Vec<f32>,
    phk: Vec<f32>,
    fsum: Vec<f32>,
}

impl Session {
    /// 解析一段。返回 `(会话, 噪声块起始偏移)`——噪声块在**末尾**（v5）。
    fn from_blob(a: &[u8]) -> (Session, usize) {
        assert_eq!(rd_u32(a, 0), MAGIC, "magic 不符：跑错内核");
        let n = rd_u32(a, 4) as usize;
        let b = rd_u32(a, 8) as usize;
        let vocab = rd_u32(a, 20) as usize;
        let fan = rd_u32(a, 24) as usize;
        let bn = b * n;

        let mut o = 28;
        // 头：gf / f_target / glocal 是 **f64**（Python 侧是 float，比值的算法在 f64 里）
        let gf = rd_f64(a, o);
        o += 8;
        let f_target = rd_f64(a, o);
        o += 8;
        let glocal = rd_f64(a, o);
        o += 8;
        let theta = rd_f32(a, o);
        o += 4;
        let reset = rd_f32(a, o);
        o += 4;
        let rr = rd_f32(a, o);
        o += 4;
        let rho = rd_f32(a, o);
        o += 4;
        let decay = rd_f32(a, o);
        o += 4;
        let tgain = rd_f32(a, o);
        o += 4;
        let fat_rho = rd_f32(a, o);
        o += 4;
        let om_fat = rd_f32(a, o);
        o += 4;
        let pown = rd_f32(a, o);
        o += 4;
        let pfat = rd_f32(a, o);
        o += 4;
        let pcross = rd_f32(a, o);
        o += 4;
        let f_run = rd_f64(a, o);
        o += 8;
        let scope_pool = rd_u32(a, o) != 0;
        o += 4;
        let ref_mode = rd_u32(a, o);
        o += 4;
        let gain_spont = rd_u32(a, o) != 0;
        o += 4;
        let nidx_k = rd_u32(a, o) as usize;
        o += 4;
        // **v5**：胶质四参 + 噪声强度（顺序与 `pack_p337` 完全一致）
        let glia_gain = rd_f32(a, o);
        o += 4;
        let glia_target = rd_f32(a, o);
        o += 4;
        let glia_tau = rd_f32(a, o);
        o += 4;
        let noise_sigma = rd_f32(a, o);
        o += 4;
        let glia_mode = rd_u32(a, o);
        o += 4;
        // **v6**：卷积场（核在 Python 里算好，逐位）
        let conv_gain = rd_f32(a, o);
        o += 4;
        let conv_r = rd_u32(a, o) as usize;
        o += 4;
        let k2 = 2 * conv_r + 1;
        let conv_k = rv_f32(a, o, k2 * k2);
        o += k2 * k2 * 4;
        let basin_depth = rd_f32(a, o);
        o += 4;
        let basin_pi = rd_f32(a, o);
        o += 4;
        let ca_len = rd_u32(a, o) as usize;
        o += 4;
        let cur_add = rv_f32(a, o, ca_len);
        o += ca_len * 4;
        let n_slow = rd_u32(a, o) as usize;
        o += 4;
        let slow_bias = rd_f32(a, o);
        o += 4;
        let g_inh = rd_f32(a, o);
        o += 4;
        let liquid_kappa = rd_f32(a, o);
        o += 4;
        let liquid_target = rd_f32(a, o);
        o += 4;
        // **她的更新律**（2026-11-30）：五个固定项，按 dict 顺序累加。
        // `law_n == 0` 时整段不执行 ⇒ 与没有律时逐位相同。
        let law_n = rd_u32(a, o) as usize;
        o += 4;
        let mut law_ty = [0u32; 8];
        let mut law_co = [0.0f32; 8];
        for q in 0..law_n.min(8) {
            law_ty[q] = rd_u32(a, o);
            o += 4;
            law_co[q] = rd_f32(a, o);
            o += 4;
        }
        // **表达式律**（2026-11-30）：定长字节码 + 常量池
        let law_len = rd_u32(a, o) as usize;
        o += 4;
        let law_code = rv_u32(a, o, law_len);
        o += law_len * 4;
        let law_clen = rd_u32(a, o) as usize;
        o += 4;
        let law_consts = rv_f32(a, o, law_clen);
        o += law_clen * 4;
        // **v10**：复值引擎（ω 的 cos/sin 由 Python 预计算）
        let complex_on = rd_u32(a, o) != 0;
        o += 4;
        let (cwx, swx, w, px, py) = if complex_on {
            let cwx = rv_f32(a, o, n);
            o += n * 4;
            let swx = rv_f32(a, o, n);
            o += n * 4;
            let w = rv_f32(a, o, bn);
            o += bn * 4;
            let px = rv_f32(a, o, bn);
            o += bn * 4;
            let py = rv_f32(a, o, bn);
            o += bn * 4;
            (cwx, swx, w, px, py)
        } else {
            // **必须是全长零数组，不能是 `Vec::new()`**（2026-11-28 踩到）：
            // 并行分支把 `w/px/py` 也放进了 `zip` 链，而 `Zip` 取**最短长度**——
            // 空 vec ⇒ 0 块 ⇒ 整个神经元循环一次都不跑，`z` 原地不动，
            // 而 `v/ref/thr` 却停在初值上。症状极像"某个机制算错了"，
            // 实际是"整步被跳过"。复值关着时它们只被引用、不被读写，长度取 `bn` 即可。
            (
                vec![0.0f32; n],
                vec![0.0f32; n],
                vec![0.0f32; bn],
                vec![0.0f32; bn],
                vec![0.0f32; bn],
            )
        };

        let leak = rv_f32(a, o, n);
        o += n * 4;
        let v = rv_f32(a, o, bn);
        o += bn * 4;
        let refc = rv_f32(a, o, bn);
        o += bn * 4;
        let z: Vec<u8> = a[o..o + bn].to_vec();
        o += bn;
        let thr = rv_f32(a, o, bn);
        o += bn * 4;
        let gain = rv_f32(a, o, n);
        o += n * 4;
        let g_slow = rv_f32(a, o, bn);
        o += bn * 4;
        // **v19**：增益更新内率
        let eta_hist = rd_f32(a, o);
        o += 4;
        let w_in = rv_f32(a, o, vocab * n);
        o += vocab * n * 4;
        // hist（批次主序）这段的偏移由调用方按同一公式算
        let steps_in = rd_u32(a, 12) as usize;
        o += b * steps_in * 4;
        let pace = rv_f32(a, o, n);
        o += n * 4;
        let pre = rv_u32(a, o, n * fan);  // 只用来建 fan-major 副本
        o += n * fan * 4;
        let wrec = rv_f32(a, o, n * fan);  // 同上
        o += n * fan * 4;
        let pid = rv_u32(a, o, n);
        o += n * 4;
        let nk = rd_u32(a, o) as usize;
        o += 4;
        let fat = rv_f32(a, o, b * nk);
        o += b * nk * 4;
        let nidx = rv_u32(a, o, n * nidx_k);
        o += n * nidx_k * 4;
        // **v5 噪声块**：长度 (steps_in+steps_sp)*bn；sigma=0 时它不存在
        let steps_in = rd_u32(a, 12) as usize;
        let steps_sp = rd_u32(a, 16) as usize;
        let noise_len = if noise_sigma != 0.0 {
            (steps_in + steps_sp) * bn
        } else {
            0
        };
        assert_eq!(
            o + noise_len * 4,
            a.len(),
            "LAYOUT：头部解析到 {o}（噪声 {noise_len} 个 f32），文件 {}",
            a.len()
        );
        assert_eq!(
            pid.iter().max().map(|m| *m as usize + 1).unwrap_or(1),
            nk,
            "池号与 fat 长度不一致"
        );
        if nidx_k > 0 {
            assert!(nidx.iter().all(|&j| (j as usize) < n), "邻域索引越界");
        }
        let mut pcnt = vec![0u32; nk];
        for &k in pid.iter() {
            pcnt[k as usize] += 1;
        }
        let recip: Vec<f32> = pcnt.iter().map(|c| 1.0f32 / (*c as f32).max(1.0)).collect();
        // **fan-major 副本**：热循环里 `wrec/pre` 按 j 取一整行，连续访问比跨步快
        let mut pre_t = vec![0u32; fan * n];
        let mut wrec_t = vec![0f32; fan * n];
        for i in 0..n {
            for j in 0..fan {
                pre_t[j * n + i] = pre[i * fan + j];
                wrec_t[j * n + i] = wrec[i * fan + j];
            }
        }
        let sess = Session {
            n,
            b,
            bn,
            fan,
            gf,
            f_target,
            theta,
            reset,
            rr,
            rho,
            decay,
            tgain,
            fat_rho,
            om_fat,
            pown,
            pfat,
            pcross,
            glocal,
            f_run,
            scope_pool,
            ref_mode,
            gain_spont,
            f_i: vec![f_target as f32; n],
            eta_hist,
            runs: build_runs(&pid, n_slow),
            t_in: 0,
            t_sp: 0,
            nidx_k,
            leak,
            pace,
            w_in,
            pid,
            nk,
            recip,
            nidx,
            pre_t,
            wrec_t,
            gain,
            v,
            refc,
            z,
            thr,
            fat,
            noise_sigma,
            glia_gain,
            glia_target,
            glia_tau,
            glia_mode,
            g_slow,
            conv_gain,
            conv_r,
            conv_k,
            conv_sm: vec![0.0; bn],
            basin_depth,
            basin_pi,
            cur_add,
            n_slow,
            slow_bias,
            g_inh,
            liquid_kappa,
            liquid_target,
            complex_on,
            cwx,
            swx,
            w,
            px,
            py,
            law_n,
            law_ty,
            law_co,
            law_code,
            law_consts,
            rec_y: vec![0.0; bn],
            gfac: vec![0.0; bn],
            pmean: vec![0.0; b],
            rec: vec![0.0; bn],
            psum: vec![0.0; b * nk],
            phk: vec![0.0; b * nk],
            fsum: vec![0.0; b],
        };
        (sess, o)
    }

    /// 跑 `steps_in + steps_sp` 步，把 `snaps`（B*N 每步）追加到 `out`。
    fn run(
        &mut self,
        steps_in: usize,
        steps_sp: usize,
        hist: &[u32],
        noise: &[f32],
        out: &mut Vec<u8>,
    ) {
        // **热循环**：把标量、标志、切片都提到循环外，z 先转成 f32 缓冲。
        // 这一步不改任何算式（逐位规则 2 仍然成立），只改访问方式。
        let Self {
            n,
            b,
            bn,
            fan,
            gf,
            f_target,
            theta,
            reset,
            rr,
            rho,
            decay,
            tgain,
            fat_rho,
            om_fat,
            pown,
            pfat,
            pcross,
            glocal,
            scope_pool,
            ref_mode,
            gain_spont,
            f_i,
            eta_hist,
            runs,
            t_in,
            t_sp,
            nidx_k,
            leak,
            pace,
            w_in,
            pid,
            nk,
            recip,
            nidx,
            pre_t,
            wrec_t,
            gain,
            v,
            refc,
            z,
            thr,
            fat,
            noise_sigma,
            glia_gain,
            glia_target,
            glia_tau,
            glia_mode,
            g_slow,
            conv_gain,
            conv_r,
            conv_k,
            conv_sm,
            basin_depth,
            basin_pi,
            cur_add,
            n_slow,
            slow_bias,
            g_inh,
            liquid_kappa,
            liquid_target,
            complex_on,
            cwx,
            swx,
            w,
            px,
            py,
            law_n,
            law_ty,
            law_co,
            law_code,
            law_consts,
            rec_y,
            gfac,
            pmean,
            rec,
            psum,
            phk,
            fsum,
            ..
        } = self;
        let (n, b, bn, fan) = (*n, *b, *bn, *fan);
        let (theta, reset, rr, rho, decay, tgain) = (*theta, *reset, *rr, *rho, *decay, *tgain);
        let (fat_rho, om_fat, pown, pfat, pcross) = (*fat_rho, *om_fat, *pown, *pfat, *pcross);
        let (scope_pool, gain_spont, nidx_k, nk) = (*scope_pool, *gain_spont, *nidx_k, *nk);
        let ref_mode = *ref_mode;
        // **v5**：胶质与噪声 —— 任一项开着就走**通用路径**（快路径逐字未改，逐位对拍仍成立）
        let (noise_sigma, glia_gain, glia_target, glia_tau) =
            (*noise_sigma, *glia_gain, *glia_target, *glia_tau);
        let glia_mode = *glia_mode;
        let use_glia = glia_gain > 0.0;
        let use_noise = noise_sigma != 0.0;
        let use_bio = use_glia
            || *liquid_kappa != 0.0
            || *g_inh != 0.0
            || use_noise
            || *basin_depth > 0.0
            || !cur_add.is_empty()
            || *complex_on
            || *n_slow > 0;
        // **v6 卷积场**：环面上的高斯平滑（核在 Python 里算好），`cur += g·(z − smooth)`
        let conv_on = *conv_gain != 0.0 && *conv_r > 0 && {
            let side = (n as f64).sqrt().round() as usize;
            side * side == n
        };
        let (conv_gain, conv_r) = (*conv_gain, *conv_r);
        if use_glia && glia_mode == 2 {
            // mode 2 在 torch 里会把 (N,) 的 leak 广播成 (B,N) 再永久改写——
            // 那是 torch 侧的既有语义，这里不复制它（宁可拒绝，不悄悄换一套动力学）。
            panic!("glia_mode=2 未进内核（Python 侧应在拒绝表里拦住）");
        }
        let steps = steps_in + steps_sp;
        let inv_bk = 1.0f32 / ((b * nk) as f32);
        let mut zf = vec![0.0f32; bn];
        let mut f_run = self.f_run;
        // **行内并行（v17，2026-11-28）**：把每个时刻「按神经元」的工作切成 `cs` 一段的块。
        // `cs` 整除 `n` ⇒ 每块**落在同一行内**，块内 `bb`/`i0` 恒定。
        // 每个元素仍只由它自己的一串算式决定（跨元素没有共享累加），
        // 所以**切块不改变任何浮点累加顺序** ⇒ 逐位不变（由 42/42 对拍守）。
        // 块长：**必须整除 `n`**（每块落在同一行内）。`bn` 太小的时候退回一整块 =
        // 单块 = 事实上的串行（rayon 一个区域的固定开销 ~18 µs，小批量上并行是净亏）。
        let cs = if bn < 4096 {
            n
        } else if n % 256 == 0 {
            256
        } else if n % 128 == 0 {
            128
        } else if n % 64 == 0 {
            64
        } else {
            n
        };
        //: 本步的输出缓冲（**不预先扩 `out`**：块写这一块，步末一次 append）
        let mut zstep = vec![0u8; bn];
        // 卷积的补边图：**一次分配、每步复用**（`B==1` 时只有一个块，没有并发问题）
        let mut conv_plane: Vec<f32> = Vec::new();
        let mut basin_buf = vec![0.0f32; bn];
        let avx2 = have_avx2();
        // **卷积索引表**（v17）：把 `% side` 提到最热循环之外。
        // 原来每个抽头、每个元素都算两次取模 ⇒ 每元素 18 次整数除法，B=8 一步实测 172 µs，
        // 而真正的乘加只有 9 次。表只依赖（`side`, `conv_r`），是**会话常量**。
        let conv_k2 = 2 * conv_r + 1;
        let conv_side = (n as f64).sqrt().round() as usize;
        let conv_ix: Vec<usize> = (0..conv_k2 * conv_side)
            .map(|t| (t % conv_side + t / conv_side + conv_side - conv_r) % conv_side)
            .collect();

        let _tm = std::time::Instant::now();
        for t in 0..steps {
            let is_in = t < steps_in;
            // `_loc_k`：输入期带 (f_run/f_target)，自发期不带（run_spont 的两个循环不同）
            let s_local = if *glocal == 0.0 {
                0.0f32
            } else if is_in {
                (*glocal * (f_run / *f_target)) as f32
            } else {
                *glocal as f32
            };
            // **`f_run/f_target` 只在输入期**（2026-11-28 修）：`run_spont` 的自发期
            // 场项是 `g_field * w_g`，**没有**这个比值。以前一直没暴露，是因为
            // 自发期 f_run≈f_target（比值≈1）；噪声一开，f_run 会动，1 ulp 的差就显形了。
            let s_field = if is_in {
                (*gf * (f_run / *f_target)) as f32
            } else {
                *gf as f32
            };
            // 逐元素、纯拷贝：串行比开一个并行区便宜（rayon 在 Windows 上一个区域约 18 µs，
            // 而这一步串行只要 4 µs —— 实测，见 `KN_PAR_PROBE`）。
            #[cfg(target_arch = "x86_64")]
            if avx2 {
                // u8→f32 的 8 宽转换（`zf` 拷贝占一步的 ~0.6 µs，值本身是精确转换）
                unsafe { zf_copy_avx2(z, &mut zf, bn) };
            } else {
                for j in 0..bn {
                    zf[j] = z[j] as f32;
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            for j in 0..bn {
                zf[j] = z[j] as f32;
            }

            if *basin_depth > 0.0 {
                // 多井项提成独立一遍（见 `basin_fill_scalar` 的注释）
                #[cfg(target_arch = "x86_64")]
                if avx2 {
                    // SAFETY: 会话启动时探过 avx2
                    unsafe {
                        basin_fill_avx2(&mut basin_buf, v, *basin_depth, *basin_pi);
                    }
                } else {
                    basin_fill_scalar(&mut basin_buf, v, *basin_depth, *basin_pi);
                }
                #[cfg(not(target_arch = "x86_64"))]
                basin_fill_scalar(&mut basin_buf, v, *basin_depth, *basin_pi);
            }

            if conv_on && b == 1 && avx2 {
                #[cfg(target_arch = "x86_64")]
                {
                    let plen = conv_side + 2 * conv_r;
                    conv_plane.resize(plen * plen, 0.0);
                    conv_plane_fill(&mut conv_plane, &zf, 0, conv_side, conv_r);
                    // SAFETY: 会话启动时探过 avx2
                    unsafe {
                        conv_row_plane_avx2(
                            &mut conv_sm[..n],
                            &conv_plane,
                            conv_side,
                            conv_k2,
                            conv_r,
                            conv_k,
                        );
                    }
                }
            } else if conv_on {
                // 环面卷积：`pad(circular, r)` + 互相关。
                // **循环重排（v17.1）**：原来是「(yy,xx) 外层、取模算源址」，每个抽头两个
                // 索引加载 + 一次整数除法；改成「(ky,kx) 外层、把一圈 xx 铺成两段连续区间」，
                // 源地址就只是 `xx + 常数`，内层连续、权重是标量 ⇒ LLVM 能向量化。
                // **每个元素看到的 (ky,kx) 顺序不变**（仍是 ky 主、kx 次）⇒ 逐位不变。
                let side = conv_side;
                let k2 = conv_k2;
                let r = conv_r;
                conv_sm.par_chunks_mut(n).enumerate().for_each(|(bb, csm)| {
                    let base = bb * n;
                    #[cfg(target_arch = "x86_64")]
                    if avx2 {
                        let plen = side + 2 * r;
                        let mut plane = vec![0.0f32; plen * plen];
                        conv_plane_fill(&mut plane, &zf, base, side, r);
                        // SAFETY: 会话启动时用 `is_x86_feature_detected!("avx2")` 探过
                        unsafe {
                            conv_row_plane_avx2(csm, &plane, side, k2, r, conv_k);
                        }
                        return;
                    }
                    let _ = avx2;
                    conv_row_scalar(csm, &zf, base, side, k2, r, &conv_ix, conv_k);
                });

            }

            // **递推输入**（v17 并行）：每个元素是 `acc = 0; for j { acc += w·z }`——
            // 和「先清零再逐个 `+=`」逐字同序（`0.0 + x` 是精确的），所以切块不改数值。
            // **复值引擎的实部源是相量 `px`，不是脉冲 `zf`**（2026-12-01 修）：
            // `run_spont` 的复值分支里 `rec` 取的是 `pxs[...]`（只有实值路径才取 `z`）。
            // 这里原来恒取 `zf`，于是第 32 步起出现单个神经元的分歧，再被混沌放大成全网。
            let rec_src: &[f32] = if *complex_on { &px } else { &zf };
            rec.par_chunks_mut(cs).enumerate().for_each(|(ci, rc)| {
                let idx0 = ci * cs;
                let bb = idx0 / n;
                let i0 = idx0 - bb * n;
                let base = bb * n;
                let len = rc.len();
                #[cfg(target_arch = "x86_64")]
                if avx2 {
                    // SAFETY: 会话启动时探过 avx2；块长是 8 的倍数（`cs` 取 64/128/256/n）
                    unsafe {
                        rec_row_avx2(rec_src, &wrec_t[..], &pre_t[..], base, i0, len, n, fan, rc);
                    }
                } else {
                    rec_scalar(rec_src, &wrec_t[..], &pre_t[..], base, i0, len, n, fan, rc);
                }
                #[cfg(not(target_arch = "x86_64"))]
                rec_scalar(rec_src, &wrec_t[..], &pre_t[..], base, i0, len, n, fan, rc);
            });
            // **复值引擎的虚部递推**（v10）：`rec_y` 与 `rec` 同序，只是源换成 `py`
            if *complex_on {
                rec_y.par_chunks_mut(cs).enumerate().for_each(|(ci, rc)| {
                    let idx0 = ci * cs;
                    let bb = idx0 / n;
                    let i0 = idx0 - bb * n;
                    let base = bb * n;
                    for (li, r) in rc.iter_mut().enumerate() {
                        let i = i0 + li;
                        let mut a = 0.0f32;
                        for j in 0..fan {
                            a += wrec_t[j * n + i] * py[base + pre_t[j * n + i] as usize];
                        }
                        *r = a;
                    }
                });
            }
            // **逐池发放**（v17）：池号连续的 `+=` 保持 i 的原始顺序 ⇒ 逐位不变
            psum.par_chunks_mut(nk).enumerate().for_each(|(bb, ps)| {
                for x in ps.iter_mut() {
                    *x = 0.0;
                }
                let base = bb * n;
                for i in 0..n {
                    ps[pid[i] as usize] += zf[base + i];
                }
            });
            for j in 0..b * nk {
                phk[j] = psum[j] * recip[j % nk];
            }
            if pfat > 0.0 || pcross > 0.0 {
                for j in 0..b * nk {
                    fat[j] = fat_rho * fat[j] + om_fat * phk[j];
                }
            }
            // **逐池发放的批内均值**（`phk.mean(1)`）——全局抑制用，注意**不是** `fsum`（那是 fat）
            for bb in 0..b {
                let mut s2 = 0.0f32;
                for k in 0..nk {
                    s2 += phk[bb * nk + k];
                }
                pmean[bb] = s2 * (1.0f32 / nk as f32);
            }
            let mut acc = 0.0f32;
            for j in 0..b * nk {
                acc += phk[j];
            }
            // **慢层不进共模**：`run_spont` 是 `phi_g = z[:, n_slow:].mean()`，
            // 但 `phk`（逐池发放）**仍含慢层**——两件事，别一起改。
            let phi_g = if *n_slow > 0 {
                // **整数计数**（v23）：`zf` 只有 0.0/1.0，逐个 f32 累加的结果**精确等于**
                // 那个整数（< 2²⁴ 时 f32 能精确表示）⇒ 换成整数求和**逐位不变**，
                // 但去掉了那条 942 深的加法依赖链（原来占一步的 ~1.4 µs）。
                let ns = *n_slow;
                let mut cnt: u32 = 0;
                for bb in 0..b {
                    for i in ns..n {
                        cnt += z[bb * n + i] as u32;
                    }
                }
                (cnt as f32) / ((b * (n - ns)) as f32)
            } else {
                acc * inv_bk
            };
            for bb in 0..b {
                let mut s = 0.0f32;
                for k in 0..nk {
                    s += fat[bb * nk + k];
                }
                fsum[bb] = s;
            }


            // **胶质**（v5）：慢 EMA + 乘性因子。与 torch 同式同序：
            // `g += (z - g)/max(tau,1)`；目标>0 时按 (g/target - 1) 回拉，否则只压。
            if use_glia {
                let tau = if glia_tau > 1.0 { glia_tau } else { 1.0 };
                // **v22**：`target > 0` 那一支是纯逐元素（一次除法 + 两次 clamp），走 AVX2。
                // 批量 B>1 时仍用下面那条并行路径（这里只做单行）。
                #[cfg(target_arch = "x86_64")]
                if avx2 && glia_target > 0.0 && b == 1 {
                    // SAFETY: 会话启动时探过 avx2
                    unsafe {
                        glia_avx2(g_slow, gfac, &zf, tau, glia_gain, glia_target, bn);
                    }
                } else {
                    glia_par(g_slow, gfac, &zf, tau, glia_gain, glia_target, bn, cs);
                }
                #[cfg(not(target_arch = "x86_64"))]
                glia_par(g_slow, gfac, &zf, tau, glia_gain, glia_target, bn, cs);
                if glia_mode == 3 {
                    for j in 0..bn {
                        rec[j] *= gfac[j];
                    }
                }
            }


            // **v20 快路条件**：AVX2 可用、非复值、`ref_mode=0`（无适应阈值）、
            // 无索引局部场（那要按邻居 gather）、胶质不在 mode 1（mode 1 要逐元素取 gfac）。
            let fast_ok = avx2
                && !*complex_on
                && ref_mode == 0
                && nidx_k == 0
                && !(use_glia && glia_mode == 1)
                && *law_n == 0
                && law_code.is_empty();  // 两种律都只在通用路径里实现
            let simple = pown == 0.0
                && pfat == 0.0
                && pcross == 0.0
                && nidx_k == 0
                && !scope_pool
                && !use_bio
                && !conv_on
                && *law_n == 0
                && law_code.is_empty();  // 同上：有律就走通用路径  // v5/v6：胶质/噪声/卷积走通用路径
            if simple {
                // `fld` 与 `loc` 都退化成 `phi_g`，逐神经元不再查 `pid`/`nidx`；
                // 算术与慢路径**逐字同形**（仍是两次减法），只去掉查表。
                // **v17 并行**：原来还有一条 `ref_mode=0` 的裸指针「最快路径」——它和这条
                // 逐字同形、42/42 对拍早已证明二者一致，所以合并掉：一条路径更好维护，
                // 也少一处要跟并行化同步的地方。
                v.par_chunks_mut(cs)
                    .zip(refc.par_chunks_mut(cs))
                    .zip(z.par_chunks_mut(cs))
                    .zip(thr.par_chunks_mut(cs))
                    .zip(zstep.par_chunks_mut(cs))
                    .enumerate()
                    .for_each(|(ci, ((((vv, rc), zz), tt), oo))| {
                    let idx0 = ci * cs;
                    let bb = idx0 / n;
                    let i0 = idx0 - bb * n;
                    let base = bb * n;
                    let tok = if is_in { hist[bb * steps_in + t] as usize } else { 0 };
                    let wrow = &w_in[tok * n..tok * n + n];
                    for li in 0..vv.len() {
                        let i = i0 + li;
                        let idx = base + i;
                        let c = if is_in {
                            wrow[i] * gain[i] - s_field * phi_g - s_local * phi_g
                        } else {
                            let b0 = pace[i] - (*gf as f32) * phi_g - s_local * phi_g;
                            if gain_spont {
                                b0 * gain[i]
                            } else {
                                b0
                            }
                        };
                        let nv = leak[i] * vv[li] + c + rec[idx] - zz[li] as f32 * reset;
                        let fresh = if ref_mode == 1 {
                            if nv > (theta + tt[li]) {
                                1.0f32
                            } else {
                                0.0f32
                            }
                        } else if (nv - theta) / theta > 0.0f32 {
                            1.0f32
                        } else {
                            0.0f32
                        };
                        let nz = if rc[li] > 0.0f32 { 0.0f32 } else { fresh };
                        if ref_mode == 1 {
                            tt[li] = decay * tt[li] + tgain * nz;
                        }
                        rc[li] = (rc[li] + rr * nz - rho).clamp(0.0, rr);
                        vv[li] = nv;
                        zz[li] = if nz != 0.0 { 1 } else { 0 };
                    }
                    oo.copy_from_slice(zz);
                });
            } else if fast_ok {
                // **v20 快路**：按 `pid` 的 run 推进（run 内池号是常量），内层没有查表，
                // 整段 AVX2 8 宽。与下面的标量路径**逐位相同**（同算式、同乘加顺序、无 FMA）。
                v.par_chunks_mut(n)
                    .zip(refc.par_chunks_mut(n))
                    .zip(z.par_chunks_mut(n))
                    .zip(zstep.par_chunks_mut(n))
                    .enumerate()
                    .for_each(|(bb, (((vv, rc), zz), oo))| {
                        let base = bb * n;
                        let tok = if is_in { hist[bb * steps_in + t] as usize } else { 0 };
                        let wrow = &w_in[tok * n..tok * n + n];
                        let phk_bb = &phk[bb * nk..bb * nk + nk];
                        let fat_bb = &fat[bb * nk..bb * nk + nk];
                        let rp = RowP {
                            is_in,
                            gain_spont,
                            scope_pool,
                            s_field,
                            s_local,
                            phi_g,
                            gf32: *gf as f32,
                            rr,
                            rho,
                            reset,
                            theta,
                            g_inh: *g_inh,
                            pfat,
                            pcross,
                            pown,
                            liq_k: *liquid_kappa,
                            liq_t: *liquid_target,
                            conv_on,
                            conv_gain,
                            basin_on: *basin_depth > 0.0,
                            noise_on: use_noise,
                            noise_sigma,
                            n_slow: *n_slow,
                            slow_bias: *slow_bias,
                            fsum: fsum[bb],
                            pmean: pmean[bb],
                        };
                        let cur_e: &[f32] = if cur_add.is_empty() {
                            &[]
                        } else {
                            &cur_add[base..base + n]
                        };
                        let basin_e: &[f32] = if rp.basin_on {
                            &basin_buf[base..base + n]
                        } else {
                            &[]
                        };
                        let conv_e: &[f32] = if conv_on {
                            &conv_sm[base..base + n]
                        } else {
                            &[]
                        };
                        let zf_e: &[f32] = if conv_on { &zf[base..base + n] } else { &[] };
                        let noise_e: &[f32] = if use_noise {
                            let o = t * bn + base;
                            &noise[o..o + n]
                        } else {
                            &[]
                        };
                        #[cfg(target_arch = "x86_64")]
                        // SAFETY: `avx2` 在会话启动时探过；切片长度都是 `n`。
                        unsafe {
                            neuron_row_avx2(
                                vv, rc, zz, wrow, &gain[..], &leak[..], &pace[..],
                                &rec[base..base + n], cur_e, basin_e, conv_e, zf_e, noise_e,
                                phk_bb, fat_bb, &runs[..], &rp,
                            );
                        }
                        oo.copy_from_slice(zz);
                    });
            } else {
            // **v17 并行**：每一行切 `cs` 一段的块；块内 `bb`/`i0` 恒定，
            // 每个元素只由自己的一串算式决定（跨元素无共享累加）⇒ 切块不改数值。
            let n_slow_v = *n_slow;
            let slow_bias_v = *slow_bias;
            let basin_depth_v = *basin_depth;
            let g_inh_v = *g_inh;
            let liq_k = *liquid_kappa;
            let liq_t = *liquid_target;
            let cplx = *complex_on;
            v.par_chunks_mut(cs)
                .zip(refc.par_chunks_mut(cs))
                .zip(z.par_chunks_mut(cs))
                .zip(thr.par_chunks_mut(cs))
                .zip(px.par_chunks_mut(cs))
                .zip(py.par_chunks_mut(cs))
                .zip(w.par_chunks_mut(cs))
                .zip(zstep.par_chunks_mut(cs))
                .enumerate()
                .for_each(|(ci, (((((((vv, rc), zz), tt), pxx), pyy), ww), oo))| {
                    let idx0 = ci * cs;
                    let bb = idx0 / n;
                    let i0 = idx0 - bb * n;
                    let base = bb * n;
                    let tok = if is_in { hist[bb * steps_in + t] as usize } else { 0 };
                    let wrow = &w_in[tok * n..tok * n + n];
                    let phk_bb = &phk[bb * nk..bb * nk + nk];
                    let fat_bb = &fat[bb * nk..bb * nk + nk];
                    let pmean_bb = pmean[bb];
                    let fsum_bb = fsum[bb];
                    // **逐池量只在块头算一遍**（v18.1）：`fld`/池项/按池 τ 的 `sc`
                    // **只依赖池号 k**，原来每个神经元都重算一次（含**一次除法**）。
                    // 预计算后循环里只查表；每项仍是「先乘、后加」且**加法顺序不变** ⇒ 逐位不变。
                    assert!(nk <= 16, "池数 >16 时请放大这些栈数组");
                    let mut fldk = [0.0f32; 16];
                    let mut tg = [0.0f32; 16];
                    let mut tf = [0.0f32; 16];
                    let mut tc = [0.0f32; 16];
                    let mut to = [0.0f32; 16];
                    let mut sc_k = [1.0f32; 16];
                    for k in 0..nk {
                        fldk[k] = if scope_pool { phk_bb[k] } else { phi_g };
                        if g_inh_v != 0.0 {
                            tg[k] = g_inh_v * (phk_bb[k] - pmean_bb);
                        }
                        if pfat > 0.0 {
                            tf[k] = pfat * fat_bb[k];
                        }
                        if pcross > 0.0 {
                            tc[k] = pcross * (fsum_bb - fat_bb[k]);
                        }
                        if pown > 0.0 {
                            to[k] = pown * phk_bb[k];
                        }
                        if liq_k != 0.0 {
                            let tgt = if liq_t != 0.0 { liq_t } else { 1e-6 };
                            let ratio = (phk_bb[k] - tgt) / tgt;
                            sc_k[k] = (1.0f32 - liq_k * ratio).clamp(0.5, 2.0);
                        }
                    }
                    for li in 0..vv.len() {
                        let i = i0 + li;
                        let idx = base + i;
                        let k = pid[i] as usize;
                        let fld = fldk[k];
                        let loc = if nidx_k > 0 {
                            let mut acc_i = 0.0f32;
                            let row = &nidx[i * nidx_k..i * nidx_k + nidx_k];
                            for &src in row {
                                acc_i += zf[base + src as usize];
                            }
                            acc_i / (nidx_k as f32)
                        } else {
                            phi_g
                        };
                        let g1 = if use_glia && glia_mode == 1 {
                            gfac[idx]
                        } else {
                            1.0f32
                        };
                        // **慢层偏置的位置分阶段**（2026-11-28）：输入期在 `cur` 成形之后、
                        // 全局抑制之前；自发期在 `cur * gain` **之前**（`run_spont` 1209 vs 1213）。
                        let _sb = if n_slow_v > 0 && i < n_slow_v { slow_bias_v } else { 0.0f32 };
                        let mut c = if is_in {
                            wrow[i] * gain[i] * g1 - s_field * fld - s_local * loc + _sb
                        } else {
                            // mode 1 的胶质因子也乘自发期的常数电流（`_syn = pace * _gf`）
                            let b0 = pace[i] * g1 - (*gf as f32) * fld - s_local * loc + _sb;
                            if gain_spont {
                                b0 * gain[i]
                            } else {
                                b0
                            }
                        };
                        // **全局抑制**（v13）：在慢层偏置之后
                        if g_inh_v != 0.0 {
                            c = c + tg[k];
                        }
                        if pfat > 0.0 {
                            c = c - tf[k];
                        }
                        if pcross > 0.0 {
                            c = c - tc[k];
                        }
                        if pown > 0.0 {
                            c = c - to[k];
                        }
                        // **顺序照抄 `run_spont`**（2026-11-28）：池项 → cur_add → 多井 → 卷积。
                        // 浮点加法不满足结合律，顺序错了就不是逐位。
                        if !cur_add.is_empty() {
                            c = c + cur_add[idx];
                        }
                        if basin_depth_v > 0.0 {
                            // 值已在这一步开头算好（`basin_fill_*`）：`c − (depth·S)` 与
                            // `c − basin_buf[idx]` 逐位相同
                            c = c - basin_buf[idx];
                        }
                        if conv_on {
                            c = c + conv_gain * (zf[idx] - conv_sm[idx]);
                        }
                        // **复值步进**（v10）：与 `run_spont` 的 complex 分支逐项同序
                        // **按池 τ（v16）**：`_lk = clamp(leak·(1−κ·(phk_k−target)/target), ≤0.999)`
                        let lk_i = if liq_k != 0.0 {
                            (leak[i] * sc_k[k]).min(0.999)
                        } else {
                            leak[i]
                        };
                        let (nv_raw, nw) = if cplx {
                            // **复值分支用未调制的 `leak`**（2026-12-01 修）：`run_spont`
                            // 的 complex 分支写的是 `leak * (...)`，按池 τ（`_lk`）只在
                            // **实值**分支里出现 ⇒ 复值路径上按池 τ 是不生效的。
                            // 这里跟着参考侧走（改参考侧会动她的动力学，要另立预注册）。
                            let lk_c = leak[i];
                            let nwv = lk_c * (swx[i] * vv[li] + cwx[i] * ww[li]) + rec_y[idx]
                                - pyy[li] * reset;
                            let nvv = lk_c * (cwx[i] * vv[li] - swx[i] * ww[li]) + c + rec[idx]
                                - pxx[li] * reset;
                            (nvv, nwv)
                        } else {
                            (lk_i * vv[li] + c + rec[idx] - zz[li] as f32 * reset, 0.0)
                        };
                        // **她的更新律**（2026-11-30）：位置与 `run_spont` 逐字对位 ——
                        // `nv` 更新之后、底噪之前；拿到律值后整条 `nv` 进 `clamp(-50, 50)`。
                        // 五项公式与累加顺序都必须与 `run_spont` 一致（含左结合）。
                        let nv_raw = if *law_n > 0 {
                            let mut lt = 0.0f32;
                            for q in 0..(*law_n) {
                                let term = match law_ty[q] {
                                    0 => tanhf_poly(nv_raw),
                                    1 => 0.1f32 * nv_raw * nv_raw,
                                    2 => -0.1f32 * nv_raw * nv_raw * nv_raw,
                                    3 => {
                                        let th = tanhf_poly(c);
                                        th * th
                                    }
                                    _ => 1.0f32,
                                };
                                let at = law_co[q] * term;
                                lt = if q == 0 { at } else { lt + at };
                            }
                            (nv_raw + lt).clamp(-50.0, 50.0)
                        } else {
                            nv_raw
                        };
                        // **表达式律**：`run_spont` 里字典律之后才是它
                        let nv_raw = if !law_code.is_empty() {
                            let le = law_eval(law_code, law_consts, nv_raw, c, zz[li] as f32);
                            (nv_raw + le).clamp(-50.0, 50.0)
                        } else {
                            nv_raw
                        };
                        // **底噪**（v5）：噪声由 Python 生成，这里只做 `nv += sigma * noise`
                        let nv = if use_noise {
                            nv_raw + noise_sigma * noise[t * bn + idx]
                        } else {
                            nv_raw
                        };
                        let fresh = if ref_mode == 1 {
                            if nv > (theta + tt[li]) {
                                1.0f32
                            } else {
                                0.0f32
                            }
                        } else if (nv - theta) / theta > 0.0f32 {
                            1.0f32
                        } else {
                            0.0f32
                        };
                        let nz = if rc[li] > 0.0f32 { 0.0f32 } else { fresh };
                        if ref_mode == 1 {
                            tt[li] = decay * tt[li] + tgain * nz;
                        }
                        rc[li] = (rc[li] + rr * nz - rho).clamp(0.0, rr);
                        if cplx {
                            // `pxs = nv/|v+iw|·nz`、`pys = nw/|v+iw|·nz`（未发放时归零）
                            let mag = (nv * nv + nw * nw).sqrt().max(1e-9);
                            pxx[li] = if nz != 0.0 { nv / mag } else { 0.0 };
                            pyy[li] = if nz != 0.0 { nw / mag } else { 0.0 };
                            ww[li] = nw;
                        }
                        vv[li] = nv;
                        zz[li] = if nz != 0.0 { 1 } else { 0 };
                    }
                    oo.copy_from_slice(zz);
                });
            }
            out.extend_from_slice(&zstep);
            // **`f_i` 的逐神经元 EMA**（v18）：与 `run_spont` 同式同序
            // `f_i = 0.9*f_i + 0.1*mean_b(z)`。`mean_b` 用**先求和再除**——
            // 实测与 torch 的 `mean(0)` 逐位相同（`sum*(1/b)` 在 b=7 时不同）。
            // `run_spont` 只在 `eta_gain >= 0` 时做这一步，这里照它的开关。
            // **输入期恒更新、自发期看 `gain_spont`**：`run_spont` 的两个循环门不同
            // （输入期判 `eta_hist >= 0`，而 `eta_hist` 在 `eta_gain<0` 时取 2.0 ⇒ 恒真；
            // 自发期判 `eta_gain >= 0`）。写成一个 `is_in || gain_spont` 就两边都对。
            if is_in || gain_spont {
                // **v22**：这段是纯逐元素（批内求和 + EMA + 每 4 步一次的 `expf_poly`），
                // 走 AVX2；`do_gain` 是"这一步要不要更新增益"。
                let tph = if is_in { *t_in } else { *t_sp };
                let do_gain = tph % 4 == 3;
                let ft = *f_target as f32;
                #[cfg(target_arch = "x86_64")]
                if avx2 {
                    // SAFETY: 会话启动时探过 avx2
                    unsafe {
                        hist_gain_avx2(
                            z,
                            f_i,
                            gain,
                            b,
                            n,
                            b as f32,
                            *eta_hist,
                            ft,
                            do_gain,
                        );
                    }
                } else {
                    hist_gain_scalar(z, f_i, gain, b, n, b as f32, *eta_hist, ft, do_gain);
                }
                #[cfg(not(target_arch = "x86_64"))]
                hist_gain_scalar(z, f_i, gain, b, n, b as f32, *eta_hist, ft, do_gain);
            }
            if is_in {
                *t_in += 1;
            } else {
                *t_sp += 1;
            }
            // **计数必须在更新之后**（f_run 用的是本步的新发放，不是上一步的）
            // 整数求和满足结合律 ⇒ 并行分段求和与逐个累加逐位相同
            let mut zc: u32 = 0;
            for j in 0..bn {
                zc += z[j] as u32;
            }
            let m = (zc as f32) / (bn as f32);
            f_run = 0.9f64 * f_run + 0.1f64 * (m as f64);

        }
        self.f_run = f_run;
        // **并行区域开销探针**（只在 `KN_PAR_PROBE` 设了的时候跑一次）：量「开一个并行区域」
        // 本身要多少 µs，以及 `bn` 个元素的串行/并行求和各要多少。用来判断
        // 步进时间到底花在算上还是花在屏障上。
        // **`expf_poly` 自检**（`KN_EXP_PROBE`）：把网格上的取值写出去，Python 侧逐位比。
        if let Ok(path) = std::env::var("KN_EXP_PROBE") {
            use std::io::Write as _;
            if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
                let mut x = -8.0f32;
                while x <= 8.0 {
                    let _ = writeln!(f, "{:e} {:e}", x, expf_poly(x));
                    x += 0.0001;
                }
            }
        }
        if let Ok(path) = std::env::var("KN_PAR_PROBE") {
            use std::io::Write as _;
            // (a) 纯区域开销：`for_each` 不产生 reduction，只分块 + 屏障
            let t0 = std::time::Instant::now();
            for _ in 0..50 {
                v.par_chunks(256).for_each(|c| {
                    std::hint::black_box(c);
                });
            }
            let par = t0.elapsed().as_secs_f64() * 1e6 / 50.0;
            // (a2) 带 reduction 的版本（原来的探针，含 map+sum 两段）
            let ta = std::time::Instant::now();
            for _ in 0..50 {
                let s: f32 = v.par_chunks(256).map(|c| c.iter().sum::<f32>()).sum();
                std::hint::black_box(s);
            }
            let par_sum = ta.elapsed().as_secs_f64() * 1e6 / 50.0;
            let t1 = std::time::Instant::now();
            for _ in 0..50 {
                let mut s = 0.0f32;
                for i in 0..bn {
                    s += v[i];
                }
                std::hint::black_box(s);
            }
            let ser = t1.elapsed().as_secs_f64() * 1e6 / 50.0;
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
            {
                let _ = writeln!(
                    f,
                    "PROBE bn={bn} threads={} for_each_us={par:.1} sum_us={par_sum:.1} serial_sum_us={ser:.1}",
                    rayon::current_num_threads()
                );
            }
        }
        if let Ok(path) = std::env::var("KN_STEP_TIMING") {
            use std::io::Write as _;
            let us = _tm.elapsed().as_secs_f64() * 1e6 / steps as f64;
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
            {
                let _ = writeln!(f, "b={b} n={n} steps={steps} us_step={us:.2}");
            }
        }
    }

    fn push_state(&self, out: &mut Vec<u8>) {
        for x in &self.v {
            out.extend_from_slice(&x.to_le_bytes());
        }
        for x in &self.refc {
            out.extend_from_slice(&x.to_le_bytes());
        }
        for x in &self.thr {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out.extend_from_slice(&self.f_run.to_le_bytes());
        out.extend_from_slice(&(self.fat.len() as u32).to_le_bytes());
        for x in &self.fat {
            out.extend_from_slice(&x.to_le_bytes());
        }
        // **v5**：胶质慢状态也随状态带出（Python 侧要它做结转/对拍）
        for x in &self.g_slow {
            out.extend_from_slice(&x.to_le_bytes());
        }
        // **v18**：发放慢 EMA（Python 侧据此更新 gain）
        for x in &self.f_i {
            out.extend_from_slice(&x.to_le_bytes());
        }
        // **v19**：增益本身也进去了（Python 只镜像，不参与计算）
        for x in &self.gain {
            out.extend_from_slice(&x.to_le_bytes());
        }
        // **v20**（2026-12-01）：虚部膜电位。`run_spont(w_start=...)` **每纪元**拿上一次
        // 收出来的 `w` 起值（`w_out`/`w_start`），所以它必须回传；不带出来的话，
        // hybrid 路径的复值结转就静默丢失，20 纪元后 D 跑偏（1.589 vs 1.566）。
        for x in &self.w {
            out.extend_from_slice(&x.to_le_bytes());
        }
    }
}

/// hist 在 blob 里的偏移（按 §一 的布局）
fn hist_offset(a: &[u8]) -> usize {
    let n = rd_u32(a, 4) as usize;
    let b = rd_u32(a, 8) as usize;
    let vocab = rd_u32(a, 20) as usize;
    let bn = b * n;
    // leak(n) + v/ref/thr(3×bn) + z(bn) + gain(n) + **g_slow(bn, v5)** + w_in(vocab×n)
    // 头：120 + v5(20) + v6(8) + 核(2r+1)²×4 + v7 的多井(8) + v9 的 cur_add(4+bn×4)
    let r = rd_u32(a, 144) as usize;
    let k2 = 2 * r + 1;
    // 布局：148 + k2²×4（卷积核结束）→ 多井 2×f32 → ca_len(u32) → cur_add
    let ca_len = rd_u32(a, 156 + k2 * k2 * 4) as usize;
    // v10：复值引擎 —— complex_on(4) + cwx(n) + swx(n) + w(bn) + px(bn) + py(bn)
    // v12/13/16：慢层 n_slow(u32) + slow_bias(f32) + g_inh(f32) + liquid κ/target(2×f32)
    // **v23**：律项（`law_n` + `law_n`×(u32,f32)）插在 `complex_on` 之前
    let law_base = 180 + k2 * k2 * 4 + ca_len * 4;
    let law_n = rd_u32(a, law_base) as usize;
    let mut lo2 = law_base + 4 + law_n * 8;
    let code_len = rd_u32(a, lo2) as usize;
    lo2 += 4 + code_len * 4;
    let clen = rd_u32(a, lo2) as usize;
    lo2 += 4 + clen * 4;
    let cx_off = lo2;
    let cx_on = rd_u32(a, cx_off) != 0;
    let cx_extra = if cx_on { 4 + 2 * n * 4 + 3 * bn * 4 } else { 4 };
    cx_off + cx_extra + n * 4 + bn * 4 * 3 + bn + n * 4 + bn * 4 + 4 + vocab * n * 4
}

/// 一次进、一次出（含状态），并**把跑完的会话交回去**（常驻模式要接着用它）。
fn run_blob(a: &[u8]) -> (Vec<u8>, Session) {
    let n = rd_u32(a, 4) as usize;
    let b = rd_u32(a, 8) as usize;
    let steps_in = rd_u32(a, 12) as usize;
    let steps_sp = rd_u32(a, 16) as usize;
    let hist = rv_u32(a, hist_offset(a), b * steps_in);
    // `from_blob` 顺带告诉调用方**噪声块从哪开始**（v5；没有噪声时它等于文件长度）
    let (mut s, o_noise) = Session::from_blob(a);
    let noise = if s.noise_sigma != 0.0 {
        rv_f32(a, o_noise, (steps_in + steps_sp) * s.bn)
    } else {
        Vec::new()
    };
    let mut out = Vec::with_capacity((steps_in + steps_sp) * b * n + 16);
    let sn = ((steps_in + steps_sp) * b * n) as u32;
    out.extend_from_slice(&sn.to_le_bytes());
    s.run(steps_in, steps_sp, &hist, &noise, &mut out);
    s.push_state(&mut out);
    (out, s)
}

fn read_frame<R: std::io::Read>(r: &mut R) -> Option<Vec<u8>> {
    let mut hdr = [0u8; 4];
    if r.read_exact(&mut hdr).is_err() {
        return None;
    }
    let n = u32::from_le_bytes(hdr) as usize;
    let mut buf = vec![0u8; n];
    r.read_exact(&mut buf).expect("帧体不完整");
    Some(buf)
}

fn main() {
    let stdio = std::env::args().any(|a| a == "--stdio");
    if !stdio {
        let a = std::fs::read("in.bin").expect("in.bin");
        let (outb, _) = run_blob(&a);
        std::fs::write("out.bin", outb).expect("out.bin");
        return;
    }
    use std::io::Write;
    let mut stdin = std::io::stdin().lock();
    let mut stdout = std::io::stdout().lock();
    let mut sess: Option<Session> = None;
    while let Some(frame) = read_frame(&mut stdin) {
        match frame[0] {
            // 1 = SETUP（payload 与旧 blob 相同）：建会话并跑第一段，回旧格式
            1 => {
                let (out, s) = run_blob(&frame[1..]);
                sess = Some(s);
                stdout.write_all(&(out.len() as u32).to_le_bytes()).unwrap();
                stdout.write_all(&out).unwrap();
            }
            // 2 = TICK：u32 steps_in, u32 steps_sp, f64 f_run, f32 gain[n], u32 hist[b*steps_in]
            2 => {
                let s = sess.as_mut().expect("TICK 之前没有 SETUP");
                let steps_in = rd_u32(&frame, 1) as usize;
                let steps_sp = rd_u32(&frame, 5) as usize;
                s.f_run = rd_f64(&frame, 9);
                // **v19**：增益由内核自己维护（每 4 步更新）；帧里那份只为保持布局，读掉不用。
                let _gain_in = rv_f32(&frame, 17, s.n);
                let hist = rv_u32(&frame, 17 + s.n * 4, s.b * steps_in);
                let noise = if s.noise_sigma != 0.0 {
                    rv_f32(
                        &frame,
                        17 + s.n * 4 + s.b * steps_in * 4,
                        (steps_in + steps_sp) * s.bn,
                    )
                } else {
                    Vec::new()
                };
                let snaps_len = ((steps_in + steps_sp) * s.bn) as u32;
                let mut out = Vec::with_capacity(snaps_len as usize + 12);
                out.extend_from_slice(&snaps_len.to_le_bytes());
                s.run(steps_in, steps_sp, &hist, &noise, &mut out);
                out.extend_from_slice(&s.f_run.to_le_bytes());
                out.extend_from_slice(&(s.fat.len() as u32).to_le_bytes());
                for x in &s.fat {
                    out.extend_from_slice(&x.to_le_bytes());
                }
                // **v18/v19**：本段末尾的 `f_i` 与 `gain`（各 n 个 f32）
                for x in &s.f_i {
                    out.extend_from_slice(&x.to_le_bytes());
                }
                for x in &s.gain {
                    out.extend_from_slice(&x.to_le_bytes());
                }
                stdout.write_all(&(out.len() as u32).to_le_bytes()).unwrap();
                stdout.write_all(&out).unwrap();
            }
            // 3 = QUERY：回 v/ref/thr/f_run/fat
            3 => {
                let s = sess.as_ref().expect("QUERY 之前没有 SETUP");
                let mut out = Vec::new();
                s.push_state(&mut out);
                stdout.write_all(&(out.len() as u32).to_le_bytes()).unwrap();
                stdout.write_all(&out).unwrap();
            }
            _ => break,
        }
        stdout.flush().unwrap();
    }
}
