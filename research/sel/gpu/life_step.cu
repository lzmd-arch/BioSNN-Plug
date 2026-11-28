// ✅ **12/12 逐位对拍通过**（2026-11-28，`python scripts/gpu_parity.py`）
//
// 覆盖 b=1、非复值、ref_mode==0、nidx_k==0、胶质非 mode1 的全部机制：
// 最小集 / 卷积 / 多井 / 胶质(mode3) / 慢层 / 池项 / 按池 τ / 底噪 / 全局抑制 /
// 外置驱动 / 多步输入 / 全开。每例比 `snaps`、`v`、`gain`、`f_i` 四样。
//
// **已接进 `hybrid_engine.run_epoch`，但默认关着**（`QS_STEP_BACKEND=cpu`）：
// 端到端实测 ~1.9×，没到「相对 CPU 内核 3×」的门槛。开关与覆盖判据见
// `scripts/gpu_step.py` 的 `_reject()`。
//
// 已知的**有意**限制：`loc`（局部场）直接取 `phi_g` ⇒ 要求 nidx_k==0；
// `phk` 用 `phk[nk]` 那一格存 `phi_g`，驱动必须按 nk+1 分配。

// 千岁步进内核 —— 持久 CUDA 版（b=1、非复值、ref_mode==0、nidx_k==0、胶质非 mode1）
//
// 逐位约定（与 Rust 内核 / `run_spont` 相同）：
//   1. **绝不 FMA**：编译必须 `-fmad=false`，乘加一律 `__fmul_rn` / `__fadd_rn`；
//   2. 每个元素自己那串算式**顺序照抄** Rust 内核；
//   3. 跨元素归约只有 `phi_g` / `psum` / `zc` / `f_i` 四处，`z` 只有 0/1 ⇒ **整数计数**，
//      整数加法可结合 ⇒ 归约顺序无关、逐位成立。
//
// **不在本内核覆盖范围内的配置一律回落 Rust 内核**（见 `gpu_step.should_use`），
// 绝不静默少算任何一项机制。

struct K {
    int n, steps_in, steps_sp, fan, k2, r, side, nk, n_slow;
    float theta, reset, rr, rho;
    float fat_rho, om_fat, pown, pfat, pcross, g_inh;
    float glocal, gf, f_target, eta_hist;
    float glia_gain, glia_target, glia_tau;
    int glia_mode, gain_spont, scope_pool, ref_mode;
    float conv_gain, basin_depth, basin_pi;
    float noise_sigma, slow_bias;
    float liquid_kappa, liquid_target;
    int has_cur;
    float w_scale;          // `w_in` 在 Python 侧已乘 scale
    // **f64 的三项**（2026-11-28 补）：Rust 内核里 `gf` / `glocal` / `f_target` 都是 f64，
    // `s_field = (gf * (f_run/f_target)) as f32` **先在 f64 里算完再降型**。
    // 用 f32 乘会差最后一位——输入期只在 `ratio == 1.0` 时碰巧相同，多步输入就露馅。
    // 追加在结构体末尾：前面所有字段的偏移不变。
    double gf_d, glocal_d, f_target_d;
    // **1 = 内核自己做状态复位**（新纪元）。宿主那 8 次 `zero_`/`fill_` 各是一次小内核启动，
    // 合计 ~0.2 ms/纪元；挪进来是零成本的。`state` 续跑时置 0（由宿主填好初值）。
    int do_reset;  // 名字避开 `float reset`（神经元的复位幅度）
};


// **卷积核权重放常量内存**：`conv_k` 原来是全局指针 ⇒ 每线程每步要发 49 条**权重加载**指令
// （地址整条 warp 相同，硬件会合并成一次事务，但**指令还在**，占的是 LSU 的发射槽）。
// 放进 `__constant__` 之后，下标在全展开后是编译期常量 ⇒ 走常量缓存广播，**零 LSU 指令**。
// 宿主侧用 `cuModuleGetGlobal_v2` + `cuMemcpyHtoD` 写（见 `scripts/gpu_step.py`）。
// r ≤ 4 ⇒ k2 ≤ 9 ⇒ **最多 81 个权重**（k2²，不是 k2！）；更大的半径走下面那条通用循环。
__constant__ float g_ck[81];

// 环面卷积的一个输出：`acc = Σ_ky Σ_kx zf[wrapped]·k[ky][kx]`，**累加顺序 ky→kx、
// 从 0.0 起**（与 Rust / `run_spont` 逐位相同）。`K2` 是编译期常量 ⇒ 内层能全展开，
// 去掉 49 次循环开销；下标各自独立算（不串成依赖链），越界只需修正一次。
template <int K2>
__device__ __forceinline__ float conv_taps(const float* __restrict__ zf,
                                           int side, int n, int r, int yy, int xx) {
    float acc = 0.0f;
#pragma unroll
    for (int ky = 0; ky < K2; ++ky) {
        int ry = yy + ky - r;
        if (ry < 0) ry += side;
        if (ry >= side) ry -= side;
        const float* prow = zf + ry * side;
#pragma unroll
        for (int kx = 0; kx < K2; ++kx) {
            int sx = xx + kx - r;
            if (sx < 0) sx += side;
            if (sx >= side) sx -= side;
            acc = __fadd_rn(acc, __fmul_rn(prow[sx], g_ck[ky * K2 + kx]));
        }
    }
    return acc;
}


// `__launch_bounds__(1024, 1)`：一个 block 铺满 1024 线程 ⇒ 每线程最多 64 个寄存器。
// 不写这条时 nvcc 会给到 70+，启动直接 `rc=701`（LAUNCH_OUT_OF_RESOURCES）。
extern "C" __launch_bounds__(1024, 1) __global__ void life_step(
    // ── 状态（跨段续） ──
    float* v, float* refc, unsigned char* z, float* gain,
    float* g_slow, float* gfac, float* f_i, float* fat, double* f_run,
    // ── 静态量 ──
    const float* leak, const float* pace, const float* w_in, const unsigned int* hist,
    const unsigned int* pre_t, const float* wrec_t, const unsigned int* pid,
    const float* recip, const float* conv_k, const float* noise, const float* cur_add,
    // ── 本步中间量（每步复用） ──
    float* zf, float* conv_sm, float* rec, float* psum, float* phk, float* pmean,
    float* fsum, float* basin_buf, unsigned char* snaps, const K k
) {
    const int n = k.n;
    const int i = (int)threadIdx.x;
    const int side = k.side;
    const int lane = i & 31;
    // **并行归约**：三处跨元素归约都是整数计数（`z` 只有 0/1 ⇒ 加法可结合），
    // 所以用共享内存上的 `atomicAdd` 做，顺序无关、逐位不变。
    // 2026-11-28 起再压一层：**warp 先 ballot+popc**，每 warp 只做一次原子加
    // （原来是每线程一次，1024 个线程抢 4 个计数器）。
    __shared__ int sp[32];      // 逐池计数
    __shared__ int sp_phi;      // 慢层之外的计数
    __shared__ int sp_zc;       // 全量计数
    // `f_run` 是 f64、`gf/glocal/f_target` 也是 f64 ⇒ `gf*(f_run/f_target)` 是一次
    // **双精度除法**。1024 个线程各算一遍等于把一步拖慢一倍（实测 2.84 → 5.52 µs）。
    // 所以只让 0 号线程算，结果放共享内存；`is_in` 是整块一致的，这个值本就逐线程相同。
    __shared__ float s_field_sh;
    __shared__ float s_local_sh;
    // 卷积的源（z 的 f32 版）搬到共享内存：32 宽的环面上，同一条 warp 的 32 条 lane
    // 在同一抽头上读的是 32 个**连续且互不同余**的地址 ⇒ 无 bank 冲突，且不再挤 L1。
    __shared__ float szf[1024];
    int t_in = 0, t_sp = 0;

    // **状态复位**（新纪元）：原来宿主每纪元要发 8 次 `zero_`/`fill_` 小内核（合计 ~0.2 ms）。
    if (k.do_reset) {
        if (i < n) {
            v[i] = 0.0f;
            refc[i] = 0.0f;
            z[i] = 0;
            g_slow[i] = 0.0f;
            gfac[i] = 1.0f;
            gain[i] = 1.0f;
            f_i[i] = k.f_target;
        }
        if (i == 0)
            for (int q = 0; q < k.nk; ++q) fat[q] = 0.0f;
    }
    // `zf` 初值。**之后由神经元阶段自己维护**（不再每步单独拷一遍）——
    // 原来那遍拷贝要多一道屏障，而屏障是这个内核最贵的东西。
    if (i < n) { zf[i] = __int2float_rn((int)z[i]); szf[i] = zf[i]; }
    if (i == 0) {
        for (int q = 0; q < k.nk; ++q) sp[q] = 0;
        sp_phi = 0;
        sp_zc = 0;
    }

    // **一步只有 4 道屏障**（原来是 13 道）。相位只按真实依赖划分：
    //   A 拿到 zf / 计数 / f_run；B 逐池量算完；C 卷积+递推+多井（只读 zf）；
    //   D 之后回到 A。**胶质、神经元、f_i/增益、计数全是逐元素的，中间不需要屏障。**
    for (int t = 0; t < k.steps_in + k.steps_sp; ++t) {
        const int is_in = (t < k.steps_in) ? 1 : 0;
        __syncthreads();  // ── A ──
        if (i == 0) {
            const double fr = *f_run;  // 线程 0 在上一步末尾写，屏障后可见
            const double frr = fr / k.f_target_d;
            // `s_local` / `s_field`：输入期带 f_run/f_target，自发期不带（照 Rust 内核）。
            // **必须整段在 f64 里算完再降型**——Rust 写的是 `(gf * (f_run/f_target)) as f32`。
            s_field_sh = is_in ? (float)(k.gf_d * frr) : (float)k.gf_d;
            s_local_sh = (k.glocal_d == 0.0) ? 0.0f
                       : (is_in ? (float)(k.glocal_d * frr) : (float)k.glocal_d);
            // **先消费、后清零**：`sp` 里装的是上一步末尾数出来的 z(t-1)，
            // 与 Rust 在这一步开头用旧 `z` 算逐池量是同一步。
            for (int q = 0; q < k.nk; ++q) psum[q] = __int2float_rn(sp[q]);
            float acc = 0.0f;
            for (int q = 0; q < k.nk; ++q) {
                phk[q] = __fmul_rn(psum[q], recip[q]);
                acc = __fadd_rn(acc, phk[q]);
            }
            if (k.pfat > 0.0f || k.pcross > 0.0f)
                for (int q = 0; q < k.nk; ++q)
                    fat[q] = __fadd_rn(__fmul_rn(k.fat_rho, fat[q]),
                                       __fmul_rn(k.om_fat, phk[q]));
            float s2 = 0.0f;
            for (int q = 0; q < k.nk; ++q) s2 = __fadd_rn(s2, phk[q]);
            pmean[0] = __fmul_rn(s2, 1.0f / (float)k.nk);
            float s3 = 0.0f;
            for (int q = 0; q < k.nk; ++q) s3 = __fadd_rn(s3, fat[q]);
            fsum[0] = s3;
            float pg;
            if (k.n_slow > 0) {
                pg = __fdiv_rn(__int2float_rn(sp_phi), (float)(n - k.n_slow));
            } else {
                pg = __fmul_rn(acc, 1.0f / (float)k.nk);
            }
            phk[k.nk] = pg;  // phi_g 借用 phk 的下一格（nk+1 长度）
            for (int q = 0; q < k.nk; ++q) sp[q] = 0;
            sp_phi = 0;
            sp_zc = 0;
        }
        __syncthreads();  // ── B ──
        const float s_field = s_field_sh;
        const float s_local = s_local_sh;

        // ── 卷积 / 递推输入 / 多井（都只读 zf） ──
        if (i < n) {
            if (k.conv_gain != 0.0f && k.r > 0) {
                // 环面回绕**只用加减**：`%` 在 GPU 上是软除法，原来每线程 98 次 ⇒
                // 单这一项就让一步多花 ~7 µs（10.4 vs 3.3）。累加顺序仍是 ky→kx、
                // 从 0.0 起 ⇒ **逐位不变**（只换了下标的算法，没动乘加顺序）。
                const int yy = i / side;
                const int xx = i - yy * side;
                float acc;
                switch (k.k2) {  // 常见半径走全展开版；其余退回通用循环
                    case 3:  acc = conv_taps<3>(szf, side, n, k.r, yy, xx); break;
                    case 5:  acc = conv_taps<5>(szf, side, n, k.r, yy, xx); break;
                    case 7:  acc = conv_taps<7>(szf, side, n, k.r, yy, xx); break;
                    case 9:  acc = conv_taps<9>(szf, side, n, k.r, yy, xx); break;
                    default: {
                        // **半径 > 4（k2 > 9）走这条通用循环**，别用模板——模板只认编译期 K2。
                        float aa = 0.0f;
                        for (int ky = 0; ky < k.k2; ++ky) {
                            int ry = yy + ky - k.r;
                            while (ry < 0) ry += side;
                            while (ry >= side) ry -= side;
                            const float* prow = szf + ry * side;
                            const float* krow = conv_k + ky * k.k2;
                            for (int kx = 0; kx < k.k2; ++kx) {
                                int sx = xx + kx - k.r;
                                while (sx < 0) sx += side;
                                while (sx >= side) sx -= side;
                                aa = __fadd_rn(aa, __fmul_rn(prow[sx], krow[kx]));
                            }
                        }
                        acc = aa;
                        break;
                    }
                }
                conv_sm[i] = acc;
            }
            float a = 0.0f;
            for (int j = 0; j < k.fan; ++j)
                a = __fadd_rn(a, __fmul_rn(wrec_t[j * n + i], zf[pre_t[j * n + i]]));
            rec[i] = a;
            // 多井：`c -= depth·sin(pi·v)`（在更新 v 之前取 v）
            if (k.basin_depth > 0.0f) {
                const float x = __fmul_rn(k.basin_pi, v[i]);
                // sinf_poly：与 Rust/Python 同一条多项式、同序乘加
                const float kk = rintf(__fmul_rn(x, 0.3183098861837907f));
                const float rr2 = __fsub_rn(__fsub_rn(x, __fmul_rn(kk, 3.140625f)),
                                            __fmul_rn(kk, 0.0009676535897932385f));
                const float r2 = __fmul_rn(rr2, rr2);
                float p = __fadd_rn(-1.0f / 5040.0f, __fmul_rn(r2, 1.0f / 362880.0f));
                p = __fadd_rn(1.0f / 120.0f, __fmul_rn(r2, p));
                p = __fadd_rn(-1.0f / 6.0f, __fmul_rn(r2, p));
                p = __fadd_rn(1.0f, __fmul_rn(r2, p));
                const float sn = __fmul_rn(rr2, p);
                const float m = __fsub_rn(kk, __fmul_rn(floorf(__fmul_rn(kk, 0.5f)), 2.0f));
                basin_buf[i] = __fmul_rn(k.basin_depth,
                                         __fmul_rn(sn, __fsub_rn(1.0f, __fmul_rn(2.0f, m))));
            }
        }
        __syncthreads();  // ── C ──

        // ── 胶质 + 神经元 + f_i/增益 + 计数：**全是逐元素**，同相位内不需要屏障 ──
        if (i < n) {
            // 本步的 z（上一步写进共享的）。**全局 `zf` 不再逐线程读写**——
            // 卷积只读 `szf`，神经元只读自己这一个元素 ⇒ 直接取共享里那一格。
            const float zcur = szf[i];
            // 胶质（v5）：慢 EMA + 乘性因子。与 torch 同式同序：
            // `g += (z - g)/max(tau,1)`；目标>0 时按 (g/target - 1) 回拉，否则只压。
            float g1 = 1.0f;
            if (k.glia_gain > 0.0f) {
                const float tau = k.glia_tau > 1.0f ? k.glia_tau : 1.0f;
                g_slow[i] = __fadd_rn(g_slow[i], __fdiv_rn(__fsub_rn(zcur, g_slow[i]), tau));
                const float gv = g_slow[i];
                float fac;
                if (k.glia_target > 0.0f) {
                    float rt = fminf(fmaxf(__fdiv_rn(gv, k.glia_target), 0.0f), 20.0f);
                    fac = fminf(fmaxf(__fsub_rn(1.0f, __fmul_rn(k.glia_gain,
                                                        __fsub_rn(rt, 1.0f))), 0.05f), 2.0f);
                } else {
                    fac = fminf(fmaxf(__fsub_rn(1.0f, __fmul_rn(k.glia_gain,
                                                        fminf(fmaxf(gv, 0.0f), 1.0f))), 0.05f), 2.0f);
                }
                gfac[i] = fac;
                // **mode 3（复发回路增益）**：Rust 在胶质之后做 `rec[j] *= gfac[j]`。
                // 之前这里漏了 ⇒ mode 3 的胶质等于没接。
                if (k.glia_mode == 3) rec[i] = __fmul_rn(rec[i], fac);
                if (k.glia_mode == 1) g1 = fac;
            }
            const int kk = pid[i];
            const float fld = k.scope_pool ? phk[kk] : phk[k.nk];
            const float loc = phk[k.nk];  // 本内核只支持 nidx_k == 0
            const float sb = (k.n_slow > 0 && i < k.n_slow) ? k.slow_bias : 0.0f;
            float c;
            if (is_in) {
                c = __fmul_rn(__fmul_rn(w_in[hist[t] * n + i], gain[i]), g1);
                c = __fsub_rn(c, __fmul_rn(s_field, fld));
                c = __fadd_rn(__fsub_rn(c, __fmul_rn(s_local, loc)), sb);
            } else {
                float b0 = __fmul_rn(pace[i], g1);
                b0 = __fsub_rn(b0, __fmul_rn(k.gf, fld));
                b0 = __fadd_rn(__fsub_rn(b0, __fmul_rn(s_local, loc)), sb);
                c = k.gain_spont ? __fmul_rn(b0, gain[i]) : b0;
            }
            if (k.g_inh != 0.0f)
                c = __fadd_rn(c, __fmul_rn(k.g_inh, __fsub_rn(phk[kk], pmean[0])));
            if (k.pfat > 0.0f) c = __fsub_rn(c, __fmul_rn(k.pfat, fat[kk]));
            if (k.pcross > 0.0f)
                c = __fsub_rn(c, __fmul_rn(k.pcross, __fsub_rn(fsum[0], fat[kk])));
            if (k.pown > 0.0f) c = __fsub_rn(c, __fmul_rn(k.pown, phk[kk]));
            if (k.has_cur) c = __fadd_rn(c, cur_add[i]);
            if (k.basin_depth > 0.0f) c = __fsub_rn(c, basin_buf[i]);
            if (k.conv_gain != 0.0f && k.r > 0)
                c = __fadd_rn(c, __fmul_rn(k.conv_gain, __fsub_rn(zcur, conv_sm[i])));
            float lk = leak[i];
            if (k.liquid_kappa != 0.0f) {
                const float tgt = (k.liquid_target != 0.0f) ? k.liquid_target : 1e-6f;
                const float sc = fminf(fmaxf(__fsub_rn(1.0f,
                        __fmul_rn(k.liquid_kappa, __fdiv_rn(__fsub_rn(phk[kk], tgt), tgt))),
                        0.5f), 2.0f);
                lk = fminf(__fmul_rn(lk, sc), 0.999f);
            }
            float nv = __fadd_rn(__fmul_rn(lk, v[i]), c);
            nv = __fadd_rn(nv, rec[i]);
            nv = __fsub_rn(nv, __fmul_rn(zcur, k.reset));
            if (k.noise_sigma != 0.0f)
                nv = __fadd_rn(nv, __fmul_rn(k.noise_sigma, noise[t * n + i]));
            const float fresh = (__fdiv_rn(__fsub_rn(nv, k.theta), k.theta) > 0.0f) ? 1.0f : 0.0f;
            const float nz = (refc[i] > 0.0f) ? 0.0f : fresh;
            float rcn = __fsub_rn(__fadd_rn(refc[i], __fmul_rn(k.rr, nz)), k.rho);
            refc[i] = fminf(fmaxf(rcn, 0.0f), k.rr);
            v[i] = nv;
            // `zf`（全局）是给 `rec` 的随机索引用的；`szf`（共享）是给卷积的。
            // **两个都要写**——上面那次"只写共享"让 `rec` 读到旧值，对拍立刻红了。
            zf[i] = nz;
            szf[i] = nz;
            z[i] = (nz != 0.0f) ? (unsigned char)1 : (unsigned char)0;
            snaps[t * n + i] = z[i];

            // ── f_i 的 EMA + 相位内每 4 步的增益（门不同，照 Rust） ──
            // **用本步的新 z（`nz`）**：Rust 的 `hist_gain_*` 拿的是神经元循环**之后**的 `z`。
            // 这条错一次就只在 `gain_spont`（`eta_gain >= 0`）下显形——`eta2` 用例专治它。
            if (is_in || k.gain_spont) {
                f_i[i] = __fadd_rn(__fmul_rn(0.9f, f_i[i]), __fmul_rn(0.1f, nz));
                const int tph = is_in ? t_in : t_sp;
                if ((tph % 4) == 3) {
                    float x = __fmul_rn(k.eta_hist, __fsub_rn(k.f_target, f_i[i]));
                    x = fminf(fmaxf(x, -8.0f), 8.0f);
                    const float tt = __fmul_rn(x, 0.125f);
                    float p = 1.0f / 40320.0f;
                    p = __fadd_rn(__fmul_rn(p, tt), 1.0f / 5040.0f);
                    p = __fadd_rn(__fmul_rn(p, tt), 1.0f / 720.0f);
                    p = __fadd_rn(__fmul_rn(p, tt), 1.0f / 120.0f);
                    p = __fadd_rn(__fmul_rn(p, tt), 1.0f / 24.0f);
                    p = __fadd_rn(__fmul_rn(p, tt), 1.0f / 6.0f);
                    p = __fadd_rn(__fmul_rn(p, tt), 0.5f);
                    p = __fadd_rn(__fmul_rn(p, tt), 1.0f);
                    p = __fadd_rn(__fmul_rn(p, tt), 1.0f);
                    const float p2 = __fmul_rn(p, p);
                    const float p4 = __fmul_rn(p2, p2);
                    const float e = __fmul_rn(p4, p4);
                    gain[i] = fminf(fmaxf(__fmul_rn(gain[i], e), 0.2f), 5.0f);
                }
            }

            // ── 计数：warp ballot + popc，每 warp 一次原子加（原来是每线程一次） ──
            // 整数加法可结合 ⇒ 归约顺序无关，**逐位不变**。
            const unsigned am = __activemask();
            const bool on = (nz != 0.0f);
            const unsigned act = __ballot_sync(am, on);
            const unsigned act_phi = __ballot_sync(am, on && (k.n_slow > 0) && (i >= k.n_slow));
            const int p0 = pid[i & ~31];
            const bool same = __all_sync(am, pid[i] == p0) != 0;
            if (lane == 0) {
                if (same) atomicAdd(&sp[p0], __popc(act));
                atomicAdd(&sp_zc, __popc(act));
                atomicAdd(&sp_phi, __popc(act_phi));
            }
            if (!same) atomicAdd(&sp[pid[i]], on ? 1 : 0);
        }
        if (is_in) ++t_in; else ++t_sp;
        __syncthreads();  // ── D ──
        if (i == 0) {
            // `m` 是 f32 除法（照 Rust：`(zc as f32) / (bn as f32)`），
            // 但 EMA 本身在 **f64** 里算——Rust 是 `0.9f64 * f_run + 0.1f64 * (m as f64)`。
            const float m = __fdiv_rn(__int2float_rn(sp_zc), (float)n);
            *f_run = 0.9 * *f_run + 0.1 * (double)m;
        }
        // 回到 A：那一道屏障覆盖 `*f_run` 的可见性
    }
}
