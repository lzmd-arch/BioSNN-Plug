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

#include <cooperative_groups.h>
namespace cg = cooperative_groups;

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
    // **索引式局部场**：`nidx_k = (2*nidx_r+1)²` 时（方形邻域、aniso=0）走掩码快路，
    // 否则宿主会把这份配置挡在门外（`gpu_step._reject`）。
    int nidx_r, nidx_k;
    // `side - 1`（`side` 是 2 的幂时就是环面回绕掩码）
    int side_mask;
    // **卷积权重直接进内核参数**（k2 ≤ 9 ⇒ 最多 81 个 float ≈ 324 字节，参数空间足够）。
    // 这样 SASS 可以把 `c[0x0][偏移]` 直接当 FADD 的操作数 ⇒ **连那条常量读都没了**；
    // 原来放 `__constant__` 时每个抽头要多一条 `LDC`（SASS 里 122 条 `LDCU`）。
    float ck[81];
    // ── **她的更新律**（`law_expr` → 字节码，2026-11-30） ──
    // `law_on == 0` 时整段不执行 ⇒ 与没有律时**逐位相同**。指令集与
    // `scripts/law_bytecode.py` 一一对应，放行判据只有那边的 `kernel_ready()`。
    // `law_slots` 是 `steps_in/steps_sp 的较大者 × law_nslot`：纯标量子树只依赖
    // 步号 `t`，而参考侧两个循环的 `t` **都从 0 起**，所以按局部步号 `tl` 取。
    int law_on;
    int law_nslot;
    const unsigned int* law_code;
    const float* law_consts;
    const float* law_slots;
    // ── **字典式更新律**（`law = {项: 系数}`，2026-11-30）──
    // 五个固定项，**按 dict 的插入顺序**累加（浮点加法不满足结合律，顺序不对就不逐位）。
    // `ldict_n == 0` ⇒ 整段不执行（与没有律时逐位相同）。
    // 项编码：0=tanh 1=sq 2=cub 3=drive2 4=bias（与 `run_spont` 的分支同序）
    int ldict_n;
    unsigned char ldict_ty[8];
    float ldict_co[8];
    // **批大小**（2026-11-30）：grid = b 块，一块一行，用 cluster 一起同步。
    // `b == 1` 时集群只有一块，整条交换路径退化成原来的样子。
    int b;
    // ── **复值引擎**（2026-11-30）──
    // `cplx == 0` 时整段不执行 ⇒ 与原来逐位相同。`cwx/swx` 是 cos/sin(ω)，
    // 由宿主用 **torch** 算（numpy 的实现差 ulp，`hybrid_engine` 里已有同样的注记）。
    int cplx;
    const float* cwx;
    const float* swx;
    // **`log2(side)`**（2026-11-30）：`side` 是 2 的幂时 `i / side` 就是右移。
    // 运行期整数除法在 SASS 里是 MUFU.RCP + 一长串 Newton（十几条），而卷积与局部场
    // **每步各算一次**。`side` 不是 2 的幂时置 -1，退回除法（两种写法逐位相同：
    // `i >> s == i / 2^s`、`i & (2^s-1) == i - (i/2^s)*2^s` 对非负整数恒等）。
    int side_sh;
};


// **卷积核权重放常量内存**：`conv_k` 原来是全局指针 ⇒ 每线程每步要发 49 条**权重加载**指令
// （地址整条 warp 相同，硬件会合并成一次事务，但**指令还在**，占的是 LSU 的发射槽）。
// 放进 `__constant__` 之后，下标在全展开后是编译期常量 ⇒ 走常量缓存广播，**零 LSU 指令**。
// 宿主侧用 `cuModuleGetGlobal_v2` + `cuMemcpyHtoD` 写（见 `scripts/gpu_step.py`）。
// r ≤ 4 ⇒ k2 ≤ 9 ⇒ **最多 81 个权重**（k2²，不是 k2！）；更大的半径走下面那条通用循环。
__constant__ float g_ck[81];
// **邻域偏移表**（2026-11-30）：`nidx_k ≤ 256`，存 (dy,dx) 对。整条 warp 同址 ⇒
// 常量广播、零 LSU。椭圆邻域在环面上是固定模板（每个神经元同一组偏移），
// 所以不需要 n×nidx_k 的索引表；主机侧从 `make_near_idx` 的第 0 行提出来即可。
__constant__ int g_nb[512];
// **每行的半宽 + 窗口掩码**（2026-11-30）：椭圆 `a²/ax² + b² ≤ r²` 在每一行 `a` 上是
// **连续**的列区间 `[-hw(a), hw(a)]`（已核：aniso = 0/0.1/0.25/0.5 都成立）。于是 133 次
// 共享读可以换成 `2r+1` 次「取一行的位图 → 移位 → popc」。`g_hm[ky]` 对应 `a = ky - r`，
// 打包成 `(窗口掩码 << 8) | 半宽`：**一条常量读同时拿到两个量**，省掉每行
// `2*hw+1` / 比较 / 变长左移 / 选择四条 ALU（13 行 × 每条 lane 每步都要算）。
// `g_hw[ky] = g_hm[ky] & 0xFF`、`wsel = g_hm[ky] >> 8`（`2*hw+1 ≥ 32` 时全 1）。
__constant__ unsigned g_hm[64];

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
        // **先把这一行的 K2 个值全部取进寄存器，再累加**：这 7 个 load 彼此独立，
        // 提前发出只付一次延迟；混在累加链里则每个 load 各等一次
        // （实测：一步耗时对 n 完全不敏感 ⇒ 瓶颈就是这条串行链）。
        float wv[K2];
#pragma unroll
        for (int kx = 0; kx < K2; ++kx) {
            int sx = xx + kx - r;
            if (sx < 0) sx += side;
            if (sx >= side) sx -= side;
            wv[kx] = prow[sx];
        }
#pragma unroll
        for (int kx = 0; kx < K2; ++kx)
            acc = __fadd_rn(acc, __fmul_rn(wv[kx], g_ck[ky * K2 + kx]));
    }
    return acc;
}


// `__launch_bounds__(1024, 1)`：一个 block 铺满 1024 线程 ⇒ 每线程最多 64 个寄存器。
// 不写这条时 nvcc 会给到 70+，启动直接 `rc=701`（LAUNCH_OUT_OF_RESOURCES）。
// ─────────────────────────────────────────────────────────────────────────────
// **她的更新律**：定长字节码的小栈机（2026-11-30）
//
// 参考侧（`scripts/m6_pools.py:990`）是 `law_expr({...})` 的 Python 闭包。这里把同一棵树
// 解释执行。**逐位契约照旧**：一律 `__f*_rn`、绝不 FMA；比较结果就是 0/1 的 f32。
//
// 指令编号必须与 `scripts/law_bytecode.py` 完全一致。
// ─────────────────────────────────────────────────────────────────────────────
enum {
    LAW_PUSH_C = 0,
    LAW_PUSH_A = 1,
    LAW_ADD = 2,
    LAW_SUB = 3,
    LAW_MUL = 4,
    LAW_DIV = 5,
    LAW_POW = 6,
    LAW_MOD = 7,
    LAW_NEG = 8,
    LAW_EQ = 9,
    LAW_NE = 10,
    LAW_LT = 11,
    LAW_LE = 12,
    LAW_GT = 13,
    LAW_GE = 14,
    LAW_AND = 15,
    LAW_OR = 16,
    LAW_SEL = 17,
    LAW_CALL = 18,
    LAW_B2F = 19,
    LAW_HALT = 20,
    LAW_JZ = 21,
    LAW_JMP = 22,
    LAW_PUSH_S = 23,
    LAW_POW_K = 24,
};

// **宽范围 exp**（`e^y`，y ∈ [−16, 16]）与 `tanh` 的**三边共用**实现（2026-12-02）。
// 原生 `tanhf` 在 CUDA 与 CPU 上不是同一实现（16% 的输入差 1–2 ulp），
// 她一写 `tanh` 项就会被踢出 GPU 通道（0.04 s/纪元 → 1.7 s）。
// 这条只由 abs / clamp / 四则 / 一次 IEEE 除法构成 ⇒ Python / Rust / CUDA 逐位相同。
__device__ __forceinline__ float exp16_poly(float y) {
    const float t = fminf(fmaxf(y, -16.0f), 16.0f) * 0.0625f;
    float p = 1.0f / 3628800.0f;
    p = __fadd_rn(__fmul_rn(p, t), 1.0f / 362880.0f);
    p = __fadd_rn(__fmul_rn(p, t), 1.0f / 40320.0f);
    p = __fadd_rn(__fmul_rn(p, t), 1.0f / 5040.0f);
    p = __fadd_rn(__fmul_rn(p, t), 1.0f / 720.0f);
    p = __fadd_rn(__fmul_rn(p, t), 1.0f / 120.0f);
    p = __fadd_rn(__fmul_rn(p, t), 1.0f / 24.0f);
    p = __fadd_rn(__fmul_rn(p, t), 1.0f / 6.0f);
    p = __fadd_rn(__fmul_rn(p, t), 0.5f);
    p = __fadd_rn(__fmul_rn(p, t), 1.0f);
    p = __fadd_rn(__fmul_rn(p, t), 1.0f);
    const float p2 = __fmul_rn(p, p);
    const float p4 = __fmul_rn(p2, p2);
    const float p8 = __fmul_rn(p4, p4);
    return __fmul_rn(p8, p8);
}

__device__ __forceinline__ float tanhf_poly(float x) {
    const float a = fabsf(x);
    const float e = exp16_poly(__fmul_rn(a, 2.0f));
    const float r = __fsub_rn(1.0f, __fdiv_rn(2.0f, __fadd_rn(e, 1.0f)));
    const float s = (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f);
    return __fmul_rn(s, r);
}

//: 与 `ast_sandbox.default_funcs()` 对位：tanh abs relu sigmoid exp sign clip min max
__device__ __forceinline__ float law_fn1(int fid, float x) {
    if (fid == 0) return tanhf_poly(x);
    if (fid == 1) return fabsf(x);
    // relu = `std::max(x, 0)`：NaN 走第一支返回 NaN、`-0.0` 原样返回（与 ATen 的 clamp_min 同）
    if (fid == 2) return (x < 0.0f) ? 0.0f : x;
    if (fid == 3) return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-x)));
    if (fid == 4) return expf(x);
    if (fid == 5) {  // sign = (0 < x) - (x < 0)，NaN 得 0（ATen 的 sgn_impl 同式）
        const float hi = (x > 0.0f) ? 1.0f : 0.0f;
        const float lo = (x < 0.0f) ? 1.0f : 0.0f;
        return __fsub_rn(hi, lo);
    }
    return 0.0f;
}

//: min/max 用 ATen 的 minimum/maximum 口径：**NaN 传播**（`fminf` 不传播，不能用）
__device__ __forceinline__ float law_fn2(int fid, float a, float b) {
    if (fid == 7) {  // min
        if (isnan(a)) return a;
        return (a < b) ? a : b;
    }
    if (fid == 8) {  // max
        if (isnan(a)) return a;
        return (a < b) ? b : a;
    }
    return 0.0f;
}

__device__ __forceinline__ float law_fn3(int fid, float x, float lo, float hi) {
    if (fid == 6) {  // clip = clamp(x, lo, hi) = min(max(x, lo), hi)
        float q = (x < lo) ? lo : x;
        q = (q > hi) ? hi : q;
        return q;
    }
    return 0.0f;
}

__device__ __forceinline__ float law_eval(
    const K& k, int tl, float av, float acur, float az)
{
    float st[16];
    int sp = 0;
    const unsigned int* __restrict__ code = k.law_code;
    const float* __restrict__ cs = k.law_consts;
    const float* __restrict__ sl = k.law_slots + (long)tl * k.law_nslot;
    int pc = 0;
    for (;;) {
        const unsigned int c = code[pc++];
        const int op = (int)(c & 0xFFu);
        const int arg = (int)(c >> 8);
        switch (op) {
            case LAW_PUSH_C:
                st[sp++] = cs[arg];
                break;
            case LAW_PUSH_A:
                // 0=v 1=cur 2=drive 3=z 4=t 5=theta 6=dt（与 `ATOMS` 同序）
                st[sp++] = (arg == 0) ? av
                         : (arg <= 2) ? acur
                         : (arg == 3) ? az
                         : (arg == 4) ? (float)tl
                         : (arg == 5) ? 0.5f
                                      : 1.0f;
                break;
            case LAW_PUSH_S:
                st[sp++] = sl[arg];
                break;
            case LAW_ADD: {
                const float b = st[sp - 1], a = st[sp - 2];
                sp -= 2;
                st[sp++] = __fadd_rn(a, b);
                break;
            }
            case LAW_SUB: {
                const float b = st[sp - 1], a = st[sp - 2];
                sp -= 2;
                st[sp++] = __fsub_rn(a, b);
                break;
            }
            case LAW_MUL: {
                const float b = st[sp - 1], a = st[sp - 2];
                sp -= 2;
                st[sp++] = __fmul_rn(a, b);
                break;
            }
            case LAW_DIV: {
                const float b = st[sp - 1], a = st[sp - 2];
                sp -= 2;
                st[sp++] = __fdiv_rn(a, b);
                break;
            }
            case LAW_NEG:
                st[sp - 1] = -st[sp - 1];
                break;
            case LAW_POW: {
                // 一般指数：torch 走 `::pow` ⇒ 与 `powf` 同源
                const float b = st[sp - 1], a = st[sp - 2];
                sp -= 2;
                st[sp++] = powf(a, b);
                break;
            }
            case LAW_MOD: {
                // `torch.remainder` = `fmod` 之后把符号掰到与**除数**一致
                const float b = st[sp - 1], a = st[sp - 2];
                sp -= 2;
                float m = fmodf(a, b);
                if (m != 0.0f && ((b < 0.0f) != (m < 0.0f))) m = __fadd_rn(m, b);
                st[sp++] = m;
                break;
            }
            case LAW_POW_K: {
                // **常量指数**：torch 的 `pow_tensor_scalar` 对这几个指数有专用快路，
                // 走的**不是** `powf`。指数按 f32 比较（torch 先把标量降到张量 dtype）。
                const float a = st[sp - 1];
                sp -= 1;
                const float e = cs[arg];
                float r;
                if (e == 2.0f) r = __fmul_rn(a, a);
                else if (e == 3.0f) r = __fmul_rn(__fmul_rn(a, a), a);
                else if (e == 0.5f) r = sqrtf(a);
                else if (e == -0.5f) r = __fdiv_rn(1.0f, sqrtf(a));
                else if (e == -1.0f) r = __fdiv_rn(1.0f, a);
                else if (e == -2.0f) r = __fdiv_rn(1.0f, __fmul_rn(a, a));
                else r = powf(a, e);
                st[sp++] = r;
                break;
            }
            case LAW_EQ:
            case LAW_NE:
            case LAW_LT:
            case LAW_LE:
            case LAW_GT:
            case LAW_GE: {
                const float b = st[sp - 1], a = st[sp - 2];
                sp -= 2;
                bool r;
                if (op == LAW_EQ) r = (a == b);
                else if (op == LAW_NE) r = (a != b);
                else if (op == LAW_LT) r = (a < b);
                else if (op == LAW_LE) r = (a <= b);
                else if (op == LAW_GT) r = (a > b);
                else r = (a >= b);
                st[sp++] = r ? 1.0f : 0.0f;
                break;
            }
            case LAW_AND: {
                const float b = st[sp - 1], a = st[sp - 2];
                sp -= 2;
                st[sp++] = ((a != 0.0f) && (b != 0.0f)) ? 1.0f : 0.0f;
                break;
            }
            case LAW_OR: {
                const float b = st[sp - 1], a = st[sp - 2];
                sp -= 2;
                st[sp++] = ((a != 0.0f) || (b != 0.0f)) ? 1.0f : 0.0f;
                break;
            }
            case LAW_SEL: {
                const float no = st[sp - 1], yes = st[sp - 2], cd = st[sp - 3];
                sp -= 3;
                st[sp++] = (cd != 0.0f) ? yes : no;
                break;
            }
            case LAW_CALL: {
                const int fid = arg >> 8;
                const int na = arg & 0xFF;
                float r;
                if (na == 1) {
                    r = law_fn1(fid, st[sp - 1]);
                } else if (na == 2) {
                    r = law_fn2(fid, st[sp - 2], st[sp - 1]);
                } else {
                    r = law_fn3(fid, st[sp - 3], st[sp - 2], st[sp - 1]);
                }
                sp -= na;
                st[sp++] = r;
                break;
            }
            case LAW_B2F:  // 布尔在栈上本来就是 0/1 的 f32
                break;
            case LAW_JZ:
                if (!(st[--sp] != 0.0f)) pc = arg;
                break;
            case LAW_JMP:
                pc = arg;
                break;
            case LAW_HALT:
            default:
                return st[sp - 1];
        }
    }
}

extern "C" __launch_bounds__(1024, 1) __global__ void life_step(
    // ── 状态（跨段续） ──
    float* v, float* refc, unsigned char* z, float* gain,
    float* g_slow, float* gfac, float* f_i, float* fat, double* f_run,
    // **复值状态**（2026-11-30）：虚部膜电位、实/虚两次发放的单位向量分量
    float* wim, float* pxv, float* pyv,
    // ── 静态量 ──
    const float* leak, const float* pace, const float* w_in, const unsigned int* hist,
    const unsigned short* pre_t, const float* wrec_t, const unsigned int* pid,
    const float* recip, const float* conv_k, const float* noise, const float* cur_add,
    // ── 本步中间量（每步复用） ──
    float* zf, float* conv_sm, float* rec, float* psum, float* phk, float* pmean,
    float* fsum, float* basin_buf, unsigned char* snaps,
    // **跨行交换缓冲**（2026-11-30）：`g_cnt` 是 2×b×(nk+2) 个 int，
    // `g_z` 是 2×b×n 字节。双缓冲 = 奇偶按步号，这样一次屏障就够。
    int* g_cnt, unsigned char* g_z, const K k
) {
    const int n = k.n;
    const int bb = (int)blockIdx.x;   // 这一块负责哪一行
    const int base = bb * n;
    const int i = (int)threadIdx.x;
    cg::cluster_group cl = cg::this_cluster();  // b==1 时退化成块内屏障

    const int side = k.side;
    // `i / side` 的移位版（`side` 是 2 的幂时）。放成常量而不是提到循环外：
    // **提到循环外要多养两个活值，而这颗内核寄存器正好卡在 64，一多就溢到 local**
    // （实测把 `yy/xx` 提出循环反而慢 0.65 µs）。
    const int side_sh = k.side_sh;
    const int side_m1 = side - 1;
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
    // **逐池量走共享内存**：线程 0 每步算完 `phk/fat/pmean/fsum` 后，其余 1023 个线程要
    // 跨屏障读它们。原来是**全局**数组 ⇒ 线程 0 的写把 L1 行作废，别人读要回 L2（~350 周期），
    // 而它们正好在神经元的关键路径上。搬进共享只要 ~30 周期。
    __shared__ float s_phk[33];   // nk ≤ 32，多一格存 phi_g
    __shared__ float s_fat[32];
    __shared__ float s_pmean;
    __shared__ float s_fsum;
    __shared__ float s_field_sh;
    __shared__ float s_local_sh;
    // `f_run` 是 f64 → f64→f32 的除法只让 0 号线程做。b>1 时各块算出的值
    // 完全相同（同一批整数和），所以各块各存一份即可，不必跨块广播。
    __shared__ double s_frun;
    // 上一行的逐池计数（`g_cnt` 的一格）。b ≤ 8、nk ≤ 32 ⇒ 最多 272 个 int。
    // **必须走共享**：线程 0 若直接从全局串行读 b*nk 格，每格各等一整个 L2 延迟
    // （b=8、nk=4 实测多花 ~1 µs）；并行搬进来之后它只读 LDS。
    // （`s_gcnt` 已删：相位 A 直接按 `cur ^ 1` 去全局读那 b×(nk+2) 个 int，
    // 少一次「搬进共享 + 一道屏障」的往返。）
    // 卷积的源（z 的 f32 版）搬到共享内存：32 宽的环面上，同一条 warp 的 32 条 lane
    // 在同一抽头上读的是 32 个**连续且互不同余**的地址 ⇒ 无 bank 冲突，且不再挤 L1。
    // **双缓冲**：卷积读 `cur`、神经元写 `nxt` ⇒ 两个相位可以并成一个（见下面的注释）
    __shared__ float szf[2][1024];
    // 复值引擎的虚部发放（`py`）：`rec_y` 与 `rec` 同序，只是源换成它。
    // 只有 `cplx` 时才写；实值路径下这块共享内存是浪费的 8 KB，换来代码只有一份。
    __shared__ float spy[2][1024];
    // **相量实部 `px`**（2026-12-01 修）：`run_spont` 的复值分支里 `rec` 用 `pxs`，
    // **不是脉冲 `z`**（只有实值路径才用 z）。内核原来拿 `szc[pj]` 喂实部，
    // 于是从第 32 步起就出现单个神经元的分歧，再被混沌放大成 8192/8192。
    __shared__ float spx[2][1024];
    // **行掩码**：一个 warp 正好是一行 32 个神经元 ⇒ `__ballot_sync` 直接给出这一行的
    // 32 位掩码。卷积的输入因此只剩 **32 个 u32**：每行读一次（全 warp 同址 ⇒ 广播、
    // 无冲突），而不是每个神经元读 49 次浮点。依据：SASS 里 240/293 条 `LDS` 是**孤立**的
    //（按行批量被编译器拆回去了）⇒ 49 次共享读每次都在白等一整个 LDS 延迟。
    __shared__ unsigned rmask[2][32];
    // **除法表**（2026-11-30）：`/b` 与 `/nidx_k` 这两个除法的**被除数都是整数且有界**
    // （`accz ∈ [0, b]`、`cnt_nb ∈ [0, nidx_k]`）⇒ 每格用**同一句 `__fdiv_rn`** 在建表时
    // 算好，之后每步只做一次 `LDS`。结果与逐线程现算**逐位相同**（IEEE 除法是确定的），
    // 但每线程每步各少一条 10–20 条指令的除法序列。`nidx_k ≤ 256` 由 `_reject` 保证。
    __shared__ float s_bdiv[33];
    __shared__ float s_ndiv[257];
    // 两个"常数倒数"也不必每步现算。
    __shared__ float s_rnk, s_rbn;

    // **状态复位**（新纪元）：原来宿主每纪元要发 8 次 `zero_`/`fill_` 小内核（合计 ~0.2 ms）。
    if (k.do_reset) {
        if (i < n) {
            v[base + i] = 0.0f;
            refc[base + i] = 0.0f;
            z[base + i] = 0;
            g_slow[base + i] = 0.0f;
            gfac[base + i] = 1.0f;
            // `gain`/`f_i` 是 **n 长**（跨行共享、按批均值更新）⇒ 各块写同样的值，
            // 各块读回自己刚写的，不需要屏障。
            gain[i] = 1.0f;
            f_i[i] = k.f_target;
            wim[base + i] = 0.0f;
            pxv[base + i] = 0.0f;
            pyv[base + i] = 0.0f;
        }
        if (i == 0)
            for (int q = 0; q < k.nk; ++q) fat[bb * k.nk + q] = 0.0f;
    }
    // `zf` 初值。**之后由神经元阶段自己维护**（不再每步单独拷一遍）——
    // 原来那遍拷贝要多一道屏障，而屏障是这个内核最贵的东西。
    if (i < n) {
        zf[base + i] = __int2float_rn((int)z[base + i]);
        szf[0][i] = zf[base + i];
        spy[0][i] = (k.cplx != 0) ? pyv[base + i] : 0.0f;
        spx[0][i] = (k.cplx != 0) ? pxv[base + i] : 0.0f;
    }
    {
        const unsigned am0 = __activemask();
        const unsigned a0 = __ballot_sync(am0, (i < n) && (z[base + i] != 0));
        if ((i & 31) == 0) rmask[0][i >> 5] = a0;
    }
    if (i == 0) {
        for (int q = 0; q < k.nk; ++q) sp[q] = 0;
        sp_phi = 0;
        sp_zc = 0;
        s_frun = *f_run;
    }
    // **初始计数槽（第 2 格）**：`phi_g` 与 `f_run` 要的是**全网络**的量，
    // 而 `sp[]` 是**逐行**的（`lphk`/`pmean`/`fsum` 都用它）。所以每步把各行的
    // 计数写进 `g_cnt`，屏障后再各自求和 —— `sp[]` 本身不动。
    // 第 2 格留给"上一步"：新纪元是 0，续跑时是上面数出来的那份。
    // **续跑（`do_reset == 0`）时先把结转的 z 数一遍**：Rust 是**每一步开头**用当前的 `z`
    // 算逐池量，而这里是在**上一步末尾**数的。新纪元第一帧的 `z` 是上个纪元留下的非零值
    // ⇒ 不补这一遍，第一帧的 `phi_g`/`phk` 就是 0（实测：纪元 0 一致、纪元 1 起全错）。
    if (!k.do_reset) {
        __syncthreads();
        if (i < n) {
            const unsigned am0 = __activemask();
            const bool on0 = (z[base + i] != 0);
            const unsigned a0 = __ballot_sync(am0, on0);
            const unsigned a0p = __ballot_sync(am0, on0 && (k.n_slow > 0) && (i >= k.n_slow));
            const int q0 = pid[i & ~31];
            const bool s0 = __all_sync(am0, pid[i] == q0) != 0;
            if ((i & 31) == 0) {
                if (s0) atomicAdd(&sp[q0], __popc(a0));
                atomicAdd(&sp_phi, __popc(a0p));
            }
            if (!s0) atomicAdd(&sp[pid[i]], on0 ? 1 : 0);
        }
        __syncthreads();
    }
    // **初始计数写进 slot 1**（第 0 步的 `cur ^ 1`）：相位 A 直接按 `cur ^ 1` 去全局读，
    // 不再需要第三格，也不再需要把整份计数搬进共享。
    if (i == 0) {
        const int cb0 = (1 * k.b + bb) * (k.nk + 2);
        for (int q = 0; q < k.nk; ++q) g_cnt[cb0 + q] = sp[q];
        g_cnt[cb0 + k.nk] = sp_phi;
        g_cnt[cb0 + k.nk + 1] = sp_zc;
    }
    // 建除法表（`cl.sync()` 之前，它本身就是一道块内屏障）
    for (int q = i; q < 33; q += n) s_bdiv[q] = __fdiv_rn(__int2float_rn(q), (float)k.b);
    if (k.nidx_k > 0)
        for (int q = i; q <= k.nidx_k && q < 257; q += n)
            s_ndiv[q] = __fdiv_rn(__int2float_rn(q), (float)k.nidx_k);
    if (i == 0) {
        s_rnk = 1.0f / (float)k.nk;
        s_rbn = 1.0f / (float)(k.b * k.nk);
    }
    cl.sync();  // 让别的行也看到 slot 1（b==1 时是块内屏障）

    // **相位划分（合并后只剩 3 道屏障）**：
    //   A 拿到 zf / 计数 / f_run；B 逐池量算完；然后**一个大相位**里做完
    //   卷积 + 递推 + 多井 + 胶质 + 神经元 + f_i/增益 + 计数（全是逐元素）。
    // 合并的**目的不是省屏障**（块内屏障实测只要 0.03 µs），而是让编译器把 49 抽头的
    // 长累加链和神经元那一段独立工作**交错发射**：实测第二条独立卷积的边际成本只有
    // 第一遍的 60% ⇒ 一步里约 40% 的卷积时间是可以被填掉的空转槽。
    // 卷积读上一层的 z、神经元写下一层的 z ⇒ `zf`（全局）与 `szf`（共享）都双缓冲。
    // **每线程状态整段留在寄存器里**（v / ref / gain / f_i / g_slow / z）。
    // 依据：这些数组**每一步都被写**，写就作废 L1 行 ⇒ 下一步的读要回 L2（~350 周期）。
    // 一步 ~20 次这样的访问 × 350 ≈ 7000 周期，**正好等于实测的"固定 2.56 µs"**，
    // 也解释了为什么一步耗时对 n 完全不敏感（不是 SM 不够，是每个线程在自己的链上排队）。
    // **只提两个**：`leak[i]`/`pace[i]` 是循环里每步都读一次的孤立 `LDG`（各要等一整个
    // 访存延迟）。全提五个（含 yy/xx/pid）会撑爆 64 个寄存器 —— 实测溢出 248 字节、
    // `all` 反而 3.72 → 3.95。**寄存器预算是硬约束，一次只能挪一两个。**
    const int kk0 = pid[i];
    // **"本 warp 是否整条都在同一个池里"是静态的** —— 每步重算一次 `__all_sync` 是白花。
    // `p0` 用 warp 内广播取，不用再读一次 `pid`。代价：两个寄存器。
    const int p0h = __shfl_sync(0xffffffffu, kk0, 0);
    const bool sameh = __all_sync(0xffffffffu, kk0 == p0h) != 0;
    // **静态掩码**：本 warp 里 `i >= n_slow` 的那些 lane。有了它，每步就少一次 ballot
    //（`act_phi` 只是 `act & m_ge`，不需要再同步一次整条 warp）。
    const unsigned m_ge = __ballot_sync(0xffffffffu, (int)i >= k.n_slow);
    const float leakk = leak[i];
    const float pacek = pace[i];
    // `cur_add` 是**静态**逐神经元常量 ⇒ 提出循环（每步省一条孤立 LDG）。
    const float curk = ((i < n) && (k.has_cur != 0)) ? cur_add[i] : 0.0f;
    float rv = (i < n) ? v[base + i] : 0.0f;
    float rrc = (i < n) ? refc[base + i] : 0.0f;
    float rg = (i < n) ? gain[i] : 1.0f;
    float rfi = (i < n) ? f_i[i] : 0.0f;
    float rgs = (i < n) ? g_slow[base + i] : 0.0f;
    float rzf = (i < n) ? __int2float_rn((int)z[base + i]) : 0.0f;
    float rw = ((i < n) && k.cplx) ? wim[base + i] : 0.0f;
    float rpx = ((i < n) && k.cplx) ? pxv[base + i] : 0.0f;
    float rpy = ((i < n) && k.cplx) ? pyv[base + i] : 0.0f;
    // cos/sin(ω) 是静态量，提出循环（与 `leak`/`pace` 同理）
    const float cwxk = (k.cplx && i < n) ? k.cwx[i] : 1.0f;
    const float swxk = (k.cplx && i < n) ? k.swx[i] : 0.0f;
    // `snaps`/`noise` 的地址每步都要算一次 `t*n+i`；改成指针每步前进 `n`。
    unsigned char* snaps_p = snaps + base + i;
    const float* noise_p = noise + base + i;  // 本线程的 z（f32，常驻）
    int cur = 0;
    for (int t = 0; t < k.steps_in + k.steps_sp; ++t) {
        const int is_in = (t < k.steps_in) ? 1 : 0;
        const int nxt = cur ^ 1;
        // **没有 ── A ──**（2026-11-30）：它原来只为「把 `s_gcnt` 搬进共享」服务。
        // 现在相位 A 直接读全局 `g_cnt`（`cl.sync()` 的释放/获取已经覆盖），
        // 而相位 A 写的东西由 ── B ── 交给大相位 ⇒ 这一步不需要再等一次。
        // **相位 A 摊到两条 warp 上**（2026-11-30）：屏障等的是「最慢那条 warp」而不是
        // 「所有 warp 加起来」。原来 phk/shfl 与 f64/phi_g 都串在 warp 0 上；现在
        // warp 1 做 sp[] 那一侧、warp 0 做 f64 与 phi_g 那一侧，两者并行 ⇒ 等的时间
        // 从「两者之和」变成「两者的最大值」。
        float myphk = 0.0f, myfat = 0.0f;
        if (i >= 32 && i < 32 + k.nk) {
            const int q = i - 32;
            myphk = __fmul_rn(__int2float_rn(sp[q]), recip[q]);
            s_phk[q] = myphk;
            if (k.pfat > 0.0f || k.pcross > 0.0f) {
                myfat = __fadd_rn(__fmul_rn(k.fat_rho, fat[bb * k.nk + q]),
                                  __fmul_rn(k.om_fat, myphk));
                s_fat[q] = myfat;
                fat[bb * k.nk + q] = myfat;
            } else {
                myfat = fat[bb * k.nk + q];
                s_fat[q] = myfat;
            }
        }
        // **求和不需要屏障**：nk ≤ 32 时池值全在 warp 1 里，lane 0 用 `__shfl` 取回。
        // `__shfl_sync` 必须整条 warp 一起执行，所以 32 条 lane 都跑这段（冗余但便宜）。
        // **取回顺序仍是 q 升序 ⇒ 加法顺序不变、逐位相同。**
        if (i >= 32 && i < 64) {
            float acc = 0.0f, s3 = 0.0f;
            for (int q = 0; q < k.nk; ++q) {
                acc = __fadd_rn(acc, __shfl_sync(0xffffffffu, myphk, q));
                s3 = __fadd_rn(s3, __shfl_sync(0xffffffffu, myfat, q));
            }
            if (i == 32) {
                s_pmean = __fmul_rn(acc, s_rnk);
                s_fsum = s3;
                // `sp[]` 的读在**本 warp**（上面那条 `if`），复位也留在本 warp：
                // `__shfl_sync` 把 32 条 lane 收在一起，读一定已经落地 ⇒ 不需要额外屏障。
                for (int q = 0; q < k.nk; ++q) sp[q] = 0;
                sp_phi = 0;
                sp_zc = 0;
            }
        }
        if (i == 0) {
            // 场增益（f64）与 `phi_g` 都留在 warp 0：`phi_g` 放不到 warp 2 的原因是
            // **n = 64 时整块只有两个 warp**（`i == 64` 不存在），而 n 最小就是 64。
            // **`frr` 只在输入期用得上**：自发期两个结果与它无关，而 f64 除法
            // 在 SASS 里是 MUFU.RCP64H + 一串 DFMA（这颗卡的 FP64 是 1/64 速率）。
            // 3032 步里只有 8 步是输入期 ⇒ 直接跳过（跳过与算完不用**逐位等价**）。
            if (is_in) {
                const double frr = s_frun / k.f_target_d;
                s_field_sh = (float)(k.gf_d * frr);
                s_local_sh = (k.glocal_d == 0.0) ? 0.0f : (float)(k.glocal_d * frr);
            } else {
                s_field_sh = (float)k.gf_d;
                s_local_sh = (k.glocal_d == 0.0) ? 0.0f : (float)k.glocal_d;
            }
            // **`phi_g` 是全网（所有行 × 所有池）的量**：n_slow>0 时是整数计数除以
            // `b*(n-n_slow)`；否则是 `Σ_j phk[j]`（j = bb*nk+q，**bb 主序**）乘
            // `1/(b*nk)`——都是整数，顺序无关，各块算出来逐位相同。
            float pg;
            if (k.n_slow > 0) {
                // 上一步（`cur ^ 1`）的计数。8 个 int 彼此独立 ⇒ 一次访存往返。
                int cntg = 0;
                for (int bb2 = 0; bb2 < k.b; ++bb2)
                    cntg += g_cnt[((cur ^ 1) * k.b + bb2) * (k.nk + 2) + k.nk];
                pg = __fdiv_rn(__int2float_rn(cntg), (float)(k.b * (n - k.n_slow)));
            } else {
                float accg = 0.0f;
                for (int bb2 = 0; bb2 < k.b; ++bb2) {
                    const int cb2 = ((cur ^ 1) * k.b + bb2) * (k.nk + 2);
                    for (int q = 0; q < k.nk; ++q)
                        accg = __fadd_rn(
                            accg, __fmul_rn(__int2float_rn(g_cnt[cb2 + q]), recip[q]));
                }
                pg = __fmul_rn(accg, s_rbn);
            }
            s_phk[k.nk] = pg;
        }
        __syncthreads();  // ── B ──
        const float s_field = s_field_sh;
        const float s_local = s_local_sh;
        const float* __restrict__ szc = szf[cur];
        float* __restrict__ szn = szf[nxt];
        const float* __restrict__ zgc = zf + cur * n;

        // ── 一个大相位：卷积 + 递推 + 多井 + 胶质 + 神经元 + f_i + 计数 ──
        if (i < n) {
            const float zcur = rzf;  // 不再读共享（省一次 LDS）
            // **三个"每线程"临时量不再走数组**：`conv_sm[i]` / `basin_buf[i]` / `rec[i]`
            // 都是同一个线程写、同一个线程读，放寄存器即可 —— 每步省 3 次写 + 3 次读。
            float v_conv = 0.0f, v_basin = 0.0f, v_rec = 0.0f, v_rec_y = 0.0f;
            if (k.conv_gain != 0.0f && k.r > 0) {
                // 环面回绕只用加减（`%` 在 GPU 上是软除法）；累加顺序仍是 ky→kx、从 0.0 起
                // ⇒ **逐位不变**（`z=0` 时加 0 是精确的，跳过与加上完全等价）。
                const int yy = (side_sh >= 0) ? (i >> side_sh) : (i / side);
                const int xx = (side_sh >= 0) ? (i & side_m1) : (i - yy * side);
                float acc = 0.0f;
                if (k.k2 == 7 && (side & (side - 1)) == 0) {
                    // 常见路径（r=3、side 是 2 的幂）：每行一次掩码广播 + 7 条谓词加。
                    const int msk = side - 1;
#pragma unroll
                    for (int ky = 0; ky < 7; ++ky) {
                        int ry = yy + ky - k.r;
                        if (ry < 0) ry += side;
                        if (ry >= side) ry -= side;
                        // **每行只做一次窗口提取**：把这一行的 7 位窗口旋转到低位，
                        // 之后 7 个抽头都是对同一个 `w7` 取固定位（编译期常量掩码）。
                        // 原来每个抽头各算一次 `(xx+kx-r)&msk` 与一次右移 ⇒ 每行 7 次；
                        // SASS 里整数/地址运算占 30%，这一步就是来砍它的。
                        const unsigned w7 =
                            __funnelshift_r(rmask[cur][ry], rmask[cur][ry],
                                            (unsigned)((xx - k.r) & msk)) & 0x7Fu;
#pragma unroll
                        for (int kx = 0; kx < 7; ++kx) {
                            // **用 `& (1u<<kx)` 而不是 `>> kx & 1`**：`kx` 是编译期常量，
                            // 前者是一条带立即数的 `ISETP`，后者要先移位再测（两条）。
                            if ((w7 & (1u << kx)) != 0u)
                                acc = __fadd_rn(acc, k.ck[ky * 7 + kx]);
                        }
                    }
                } else {
                    switch (k.k2) {
                        case 3:  acc = conv_taps<3>(szc, side, n, k.r, yy, xx); break;
                        case 5:  acc = conv_taps<5>(szc, side, n, k.r, yy, xx); break;
                        case 9:  acc = conv_taps<9>(szc, side, n, k.r, yy, xx); break;
                        default: {
                            float aa = 0.0f;
                            for (int ky = 0; ky < k.k2; ++ky) {
                                int ry = yy + ky - k.r;
                                while (ry < 0) ry += side;
                                while (ry >= side) ry -= side;
                                const float* prow = szc + ry * side;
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
                }
                v_conv = acc;
            }
            // **从共享内存取数**：`pre_t` 是静态的随机索引，走全局是**非合并 gather**
            // （实测 8 次约 0.85 µs，占一步的 17%）；共享内存即使有 bank 冲突也只是
            // 几路串行，远好过 8 次全局分散事务。取到的值与原全局缓冲**完全相同**。
            // **`rec` 改读掩码没赚（实测 3.82 → 3.84）**：32 个 u32 的随机索引仍有冲突，
            // 而多出来的移位/与比省下的那次 `FMUL` 更贵。已回退，留此注记。
            // **实部与虚部合成一条循环**（2026-11-30）：`rec_y` 用的是**同一批**
            // `wrec_t[j*n+i]` 与 `pre_t[j*n+i]`，原来两个循环各读一遍 ⇒ 每线程每步多
            // fan 次权重读 + fan 次下标读。合成之后每条抽头只读一次。
            // **两条累加链各自的 j 顺序不变**（a 与 a_y 互不依赖）⇒ 逐位相同。
            float a = 0.0f, a_y = 0.0f;
            if (k.cplx) {
                const float* __restrict__ spc = spy[cur];
                const float* __restrict__ spxc = spx[cur];
                for (int j = 0; j < k.fan; ++j) {
                    const float w = wrec_t[j * n + i];
                    const int pj = (int)pre_t[j * n + i];
                    a = __fadd_rn(a, __fmul_rn(w, spxc[pj]));
                    a_y = __fadd_rn(a_y, __fmul_rn(w, spc[pj]));
                }
            } else {
                for (int j = 0; j < k.fan; ++j)
                    a = __fadd_rn(a, __fmul_rn(wrec_t[j * n + i], szc[pre_t[j * n + i]]));
            }
            v_rec = a;
            v_rec_y = a_y;
            // 多井：`c -= depth·sin(pi·v)`（在更新 v 之前取 v）
            if (k.basin_depth > 0.0f) {
                const float x = __fmul_rn(k.basin_pi, rv);  // 用寄存器里的 v（更新前）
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
                v_basin = __fmul_rn(k.basin_depth,
                                         __fmul_rn(sn, __fsub_rn(1.0f, __fmul_rn(2.0f, m))));
            }
            // 胶质（v5）：慢 EMA + 乘性因子。与 torch 同式同序：
            // `g += (z - g)/max(tau,1)`；目标>0 时按 (g/target - 1) 回拉，否则只压。
            float g1 = 1.0f;
            if (k.glia_gain > 0.0f) {
                const float tau = k.glia_tau > 1.0f ? k.glia_tau : 1.0f;
                rgs = __fadd_rn(rgs, __fdiv_rn(__fsub_rn(zcur, rgs), tau));
                const float gv = rgs;
                float fac;
                if (k.glia_target > 0.0f) {
                    float rt = fminf(fmaxf(__fdiv_rn(gv, k.glia_target), 0.0f), 20.0f);
                    fac = fminf(fmaxf(__fsub_rn(1.0f, __fmul_rn(k.glia_gain,
                                                        __fsub_rn(rt, 1.0f))), 0.05f), 2.0f);
                } else {
                    fac = fminf(fmaxf(__fsub_rn(1.0f, __fmul_rn(k.glia_gain,
                                                        fminf(fmaxf(gv, 0.0f), 1.0f))), 0.05f), 2.0f);
                }
                gfac[base + i] = fac;
                // **mode 3（复发回路增益）**：Rust 在胶质之后做 `rec[j] *= gfac[j]`。
                if (k.glia_mode == 3) v_rec = __fmul_rn(v_rec, fac);  // 复发回路增益
                if (k.glia_mode == 1) g1 = fac;
            }
            // **把这一相位要用的全局量一次全读进寄存器**。它们彼此独立 ⇒ 提前发出只付
            // 一次访存延迟；混在依赖链里则每个 load 各等一次。依据：一步耗时对 n **完全
            // 不敏感**（256/512/1024 神经元都是 2.56 µs）⇒ 瓶颈就是"每线程十几次串行访存"，
            // 不是 SM、不是 warp 数、也不是指令数。
            // **延后一步的 f_i**（见循环末尾的注释）：读第 `t-1` 步的 `g_z`，
            // 跨块可见性由**上一步**的 `cl.sync()` 覆盖，这里不需要任何屏障。
            if (t > 0 && (((t - 1) < k.steps_in) || k.gain_spont)) {
                // Rust：`acc = 0f32; for bb { acc += z[bb*n+i] as f32 }`，按 bb 升序
                float accz = 0.0f;
                for (int bb2 = 0; bb2 < k.b; ++bb2)
                    accz = __fadd_rn(
                        accz,
                        __int2float_rn((int)g_z[(cur ^ 1) * (k.b * n) + bb2 * n + i]));
                rfi = __fadd_rn(__fmul_rn(0.9f, rfi), __fmul_rn(0.1f, s_bdiv[(int)accz]));
                const int tph = ((t - 1) < k.steps_in) ? (t - 1) : (t - 1 - k.steps_in);
                if ((tph % 4) == 3) {
                    float x = __fmul_rn(k.eta_hist, __fsub_rn(k.f_target, rfi));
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
                    rg = fminf(fmaxf(__fmul_rn(rg, e), 0.2f), 5.0f);
                }
            }
            const int kk = kk0;
            const float lv = rv;
            const float lrc = rrc;
            const float lgain = rg;
            const float lpace = pacek;
            const float lphk = s_phk[kk];
            const float lpg = s_phk[k.nk];  // phi_g（loc；本内核只支持 nidx_k == 0）
            const float lpm = s_pmean;
            const float lfs = s_fsum;
            const float lfat = s_fat[kk];
            const float lcs = v_conv;
            const float lbs = v_basin;
            const float lk0 = leakk;
            const float lrec = v_rec;
            const float lrec_y = v_rec_y;
            const float lw = rw;

            const float lnoise =
                (k.noise_sigma != 0.0f) ? noise[t * (k.b * n) + base + i] : 0.0f;
            const float lcur = curk;

            const float fld = k.scope_pool ? lphk : lpg;
            // **局部场**（2026-11-30）：`nidx_k == 0` 时就是 `phi_g`；否则数邻域里
            // 有多少个在发放。`z` 只有 0/1 ⇒ 整数计数，与求和顺序无关 ⇒ 内核可以
            // 按任意顺序数（Rust 用 `nidx` 表，这里用固定模板）。
            float loc = lpg;
            if (k.nidx_k > 0) {
                // **行掩码 + popc**：`rmask[cur][ry]` 是那一行 32 个神经元的发放位图。
                // 把窗口旋到低位、取 `2*hw+1` 位、popc ⇒ 一个整数计数。
                // `z` 只有 0/1 ⇒ 与逐个累加**逐位相同**，只是不再做 133 次 LDS。
                const int msk = k.side_mask;  // side 是 2 的幂（`_reject` 保证）
                const int yy0 = i >> side_sh;
                const int xx0 = i & side_m1;
                int cnt_nb = 0;
                const int nrows = 2 * k.nidx_r + 1;
                if (nrows <= 16) {
                    // **定长展开 + 提前退出**：运行期上界的循环编译器不展开，13 行就变成
                    // 13 条串起来的「取常量 → 取行 → 移位 → popc → 加」，实测这一步 0.70 µs。
                    const int r0 = k.nidx_r;
#pragma unroll
                    for (int ky = 0; ky < 16; ++ky) {
                        if (ky >= nrows) break;
                        const unsigned hm = g_hm[ky];
                        const int hw = (int)(hm & 0xFFu);
                        const int ry = (yy0 + ky - r0) & msk;
                        const unsigned wrow =
                            __funnelshift_r(rmask[cur][ry], rmask[cur][ry],
                                            (unsigned)((xx0 - hw) & msk));
                        cnt_nb += __popc(wrow & (hm >> 8));
                    }
                } else {
                    for (int ky = 0; ky < nrows; ++ky) {
                        const unsigned hm = g_hm[ky];
                        const int hw = (int)(hm & 0xFFu);
                        // `side` 是 2 的幂 ⇒ `(yy0 + ky - r) & msk` 就是环面回绕（补码下负数也对），
                        // 省掉每行两条带分支的 `ISETP`。
                        const int ry = (yy0 + ky - k.nidx_r) & msk;
                        const unsigned wrow =
                            __funnelshift_r(rmask[cur][ry], rmask[cur][ry],
                                            (unsigned)((xx0 - hw) & msk));
                        cnt_nb += __popc(wrow & (hm >> 8));
                    }
                }
                loc = s_ndiv[cnt_nb];
            }
            const float sb = (k.n_slow > 0 && i < k.n_slow) ? k.slow_bias : 0.0f;
            float c;
            if (is_in) {
                // **只在输入期读**：这条 load 原来是无条件的，而 264 步里只有 8 步用得上。
                c = __fmul_rn(__fmul_rn(w_in[hist[bb * k.steps_in + t] * n + i], lgain), g1);
                c = __fsub_rn(c, __fmul_rn(s_field, fld));
                c = __fadd_rn(__fsub_rn(c, __fmul_rn(s_local, loc)), sb);
            } else {
                float b0 = __fmul_rn(lpace, g1);
                b0 = __fsub_rn(b0, __fmul_rn(k.gf, fld));
                b0 = __fadd_rn(__fsub_rn(b0, __fmul_rn(s_local, loc)), sb);
                c = k.gain_spont ? __fmul_rn(b0, lgain) : b0;
            }
            if (k.g_inh != 0.0f)
                c = __fadd_rn(c, __fmul_rn(k.g_inh, __fsub_rn(lphk, lpm)));
            // **这五项去掉分支**：系数为 0 时乘出 0.0，而 `c ± 0.0` 对有限值**精确**，
            // 所以"算一遍加 0"与"跳过"逐位等价。分支全是均匀的、她这套配置每次都走，
            // 留着只是多一条 `ISETP + BRA`。`has_cur` 与 `noise` 不能这样处理（越界读）。
            c = __fsub_rn(c, __fmul_rn(k.pfat, lfat));
            c = __fsub_rn(c, __fmul_rn(k.pcross, __fsub_rn(lfs, lfat)));
            c = __fsub_rn(c, __fmul_rn(k.pown, lphk));
            if (k.has_cur) c = __fadd_rn(c, lcur);
            c = __fsub_rn(c, lbs);                       // 多井：关掉时 `lbs` 恒 0
            c = __fadd_rn(c, __fmul_rn(k.conv_gain, __fsub_rn(zcur, lcs)));
            float lk = lk0;
            if (k.liquid_kappa != 0.0f) {
                const float tgt = (k.liquid_target != 0.0f) ? k.liquid_target : 1e-6f;
                const float sc = fminf(fmaxf(__fsub_rn(1.0f,
                        __fmul_rn(k.liquid_kappa, __fdiv_rn(__fsub_rn(lphk, tgt), tgt))),
                        0.5f), 2.0f);
                lk = fminf(__fmul_rn(lk, sc), 0.999f);
            }
            float nv, nw = 0.0f;
            if (k.cplx) {
                // 与 Rust 逐项同序（左结合）：
                //   nw = lk*(swx*v + cwx*w) + rec_y - py*reset
                //   nv = lk*(cwx*v - swx*w) + c + rec - px*reset
                nw = __fadd_rn(__fmul_rn(swxk, lv), __fmul_rn(cwxk, lw));
                nw = __fmul_rn(lk0, nw);  // 复值分支用未调制的 leak（同 run_spont）
                nw = __fadd_rn(nw, lrec_y);
                nw = __fsub_rn(nw, __fmul_rn(rpy, k.reset));
                nv = __fsub_rn(__fmul_rn(cwxk, lv), __fmul_rn(swxk, lw));
                nv = __fmul_rn(lk0, nv);
                nv = __fadd_rn(nv, c);
                nv = __fadd_rn(nv, lrec);
                nv = __fsub_rn(nv, __fmul_rn(rpx, k.reset));
            } else {
                nv = __fadd_rn(__fmul_rn(lk, lv), c);
                nv = __fadd_rn(nv, lrec);
                nv = __fsub_rn(nv, __fmul_rn(zcur, k.reset));
            }
            // **字典式更新律**（`law={项: 系数}`）：位置与 `run_spont` 逐字对位 —— 在
            // `nv` 更新之后、表达式律之前。**按 dict 的插入顺序**累加，最后整条进 clamp。
            if (k.ldict_n > 0) {
                float lt = 0.0f;
                for (int q = 0; q < k.ldict_n; ++q) {
                    const int ty = (int)k.ldict_ty[q];
                    const float a = k.ldict_co[q];
                    float term;
                    if (ty == 0) term = tanhf_poly(nv);
                    else if (ty == 1) term = __fmul_rn(__fmul_rn(0.1f, nv), nv);
                    else if (ty == 2) term = __fmul_rn(__fmul_rn(__fmul_rn(-0.1f, nv), nv), nv);
                    else if (ty == 3) {
                        const float th = tanhf_poly(c);
                        term = __fmul_rn(th, th);  // `torch.tanh(cur) ** 2` 走标量快路 ⇒ t*t
                    } else term = 1.0f;
                    const float at = __fmul_rn(a, term);
                    lt = (q == 0) ? at : __fadd_rn(lt, at);
                }
                float q2 = __fadd_rn(nv, lt);
                q2 = (q2 < -50.0f) ? -50.0f : q2;
                q2 = (q2 > 50.0f) ? 50.0f : q2;
                nv = q2;
            }
            // **她的更新律**：位置与 `run_spont` 逐字对位 —— 在 `nv` 更新之后、
            // 底噪之前；参考侧拿到律值后整条 `nv` 进 `clamp(-50, 50)`。
            // `t` 在参考侧的两个循环里**都从 0 起**，所以按局部步号 `tl` 取标量槽。
            if (k.law_on) {
                const int tl = (t < k.steps_in) ? t : (t - k.steps_in);
                const float le = law_eval(k, tl, nv, c, zcur);
                float q = __fadd_rn(nv, le);
                q = (q < -50.0f) ? -50.0f : q;
                q = (q > 50.0f) ? 50.0f : q;
                nv = q;
            }
            if (k.noise_sigma != 0.0f)
                nv = __fadd_rn(nv, __fmul_rn(k.noise_sigma, lnoise));
            // **把除法的符号换成比较**：GPU 没有硬件除法，`__fdiv_rn` 是 10–20 条指令，
            // 而这一步每线程每步都要做。除数 `theta > 0` ⇒ 商的符号就是 `nv - theta` 的符号
            // （只要不下溢；我们的量级 1e-6 以上、theta≈0.5，不可能下溢）⇒ **逐位等价**。
            const float fresh = (nv > k.theta) ? 1.0f : 0.0f;
            const float nz = (lrc > 0.0f) ? 0.0f : fresh;
            float rcn = __fsub_rn(__fadd_rn(lrc, __fmul_rn(k.rr, nz)), k.rho);
            rrc = fminf(fmaxf(rcn, 0.0f), k.rr);
            rv = nv;
            // **下一层**的 z 只写共享（卷积用）；`rec` 也从共享取数 ⇒ 全局 `zf` 不必再写。
            if (k.cplx) {
                // `mag = sqrt(nv²+nw²)`，下限 1e-9；**未发放时 px/py 归零 ⇒ 那次开方与两个
                // IEEE 除法都不必算**。放到分支里之后，只有真发放的那 ~14% 才付这笔钱
                // （实测 −0.106 µs/步）。逐位不变：未发放时两者本来就是 0。
                const bool fired = (nz != 0.0f);
                float npx = 0.0f, npy = 0.0f;
                if (fired) {
                    const float mag = fmaxf(
                        __fsqrt_rn(__fadd_rn(__fmul_rn(nv, nv), __fmul_rn(nw, nw))), 1e-9f);
                    npx = __fdiv_rn(nv, mag);
                    npy = __fdiv_rn(nw, mag);
                }
                rpx = npx;
                rpy = npy;
                rw = nw;
            }
            szn[i] = nz;
            if (k.cplx) {
                spy[nxt][i] = rpy;
                spx[nxt][i] = rpx;
            }
            rzf = nz;
            snaps[t * (k.b * n) + base + i] =
                (nz != 0.0f) ? (unsigned char)1 : (unsigned char)0;

            // **f_i 的 EMA 挪到集群屏障之后**（b>1 要读所有行的 z）。b=1 时
            // `accz = 0 + nz`、`accz / 1.0f == nz` ⇒ 与原来的 `0.1f * nz` 逐位相同。

            // ── 计数：warp ballot + popc，每 warp 一次原子加（原来是每线程一次） ──
            // 整数加法可结合 ⇒ 归约顺序无关，**逐位不变**。
            const unsigned am = __activemask();
            const bool on = (nz != 0.0f);
            const unsigned act = __ballot_sync(am, on);
            const unsigned act_phi = (k.n_slow > 0) ? (act & m_ge) : 0u;
            const bool same = sameh;
            if (lane == 0) {
                const int p0 = p0h;
                rmask[nxt][i >> 5] = act;  // 下一层的行掩码
                if (same) atomicAdd(&sp[p0], __popc(act));
                atomicAdd(&sp_zc, __popc(act));
                atomicAdd(&sp_phi, __popc(act_phi));
            }
            if (!same) atomicAdd(&sp[pid[i]], on ? 1 : 0);
            // 本行的 z 写进交换缓冲（双缓冲按 `cur`，与 szf/rmask 同一套奇偶）
            g_z[cur * (k.b * n) + base + i] =
                (nz != 0.0f) ? (unsigned char)1 : (unsigned char)0;
        }
        __syncthreads();  // ── C ──（本块的 sp[] 到这里才齐）
        if (i == 0) {
            const int cb = (cur * k.b + bb) * (k.nk + 2);
            for (int q = 0; q < k.nk; ++q) g_cnt[cb + q] = sp[q];
            g_cnt[cb + k.nk] = sp_phi;
            g_cnt[cb + k.nk + 1] = sp_zc;
        }
        cl.sync();  // ── 跨块 ──（**所有线程**都要到，不能放进 if 里）
        // **f_i（z 的批均值）延后一步、挪进下一步的大相位**（2026-11-30）：
        // 它读的是上一步的 `g_z`（`cl.sync()` 之后才齐），本身与下一步的卷积/递推
        // **互不依赖**，放进大相位就能被那里的访存空转槽吸收；留在这一步末尾则是一条
        // 纯串行的尾巴（实测 0.286 µs）。**数与加法顺序都不变**，只是晚一步算。
        // `tph` 也不再靠计数器，直接由步号推（第 `t-1` 步：输入期是 `t-1`，
        // 自发期是 `t-1-steps_in` —— 参考侧两个循环的 `t` 都从 0 起）。
        if (i == 0) {
            int szc = 0;
            for (int bb2 = 0; bb2 < k.b; ++bb2)
                szc += g_cnt[(cur * k.b + bb2) * (k.nk + 2) + k.nk + 1];
            // `m` 是 f32 除法（照 Rust：`(zc as f32) / (bn as f32)`），EMA 本身在 **f64** 里算
            const float m = __fdiv_rn(__int2float_rn(szc), (float)(k.b * n));
            s_frun = 0.9 * s_frun + 0.1 * (double)m;
        }
        cur = nxt;  // 全线程一致地翻转双缓冲
    }
    // **补最后一步的 f_i**（它被延后了一步，循环里没人算它）。
    // 循环末尾 `cur = nxt` 已翻过一次，所以最后一步的数据仍在 `g_z[cur ^ 1]`。
    if (i < n) {
        const int tl = k.steps_in + k.steps_sp;
        if (tl > 0 && (((tl - 1) < k.steps_in) || k.gain_spont)) {
            float accz = 0.0f;
            for (int bb2 = 0; bb2 < k.b; ++bb2)
                accz = __fadd_rn(
                    accz, __int2float_rn((int)g_z[(cur ^ 1) * (k.b * n) + bb2 * n + i]));
            rfi = __fadd_rn(__fmul_rn(0.9f, rfi), __fmul_rn(0.1f, s_bdiv[(int)accz]));
            const int tph = ((tl - 1) < k.steps_in) ? (tl - 1) : (tl - 1 - k.steps_in);
            if ((tph % 4) == 3) {
                float x = __fmul_rn(k.eta_hist, __fsub_rn(k.f_target, rfi));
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
                rg = fminf(fmaxf(__fmul_rn(rg, e), 0.2f), 5.0f);
            }
        }
    }
    // 整段循环里状态只在寄存器；**纪元末尾一次性写回**（下一次启动从这里接着走）。
    if (i < n) {
        v[base + i] = rv;
        refc[base + i] = rrc;
        gain[i] = rg;
        f_i[i] = rfi;
        g_slow[base + i] = rgs;
        z[base + i] = (rzf != 0.0f) ? (unsigned char)1 : (unsigned char)0;
        wim[base + i] = rw;
        pxv[base + i] = rpx;
        pyv[base + i] = rpy;
    }
    // `f_run` 是全局状态：各块的值相同，只让 0 号块写
    if (bb == 0 && i == 0) *f_run = s_frun;
}
