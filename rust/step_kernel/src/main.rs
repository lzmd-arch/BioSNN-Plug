// 步进内核 v5（P3.7 前向段）：照 `run_spont` 的表达式顺序与常数，输入期 + 自发期，**支持 B>1**。
// 不做 exp（增益更新留 Python），不做 STDP/归一化，不碰档案。
//
// 逐位规则（承接 P3.2/P3.5/P3.7）：
//   1. 常数由头部给（含 `om_fat`、`glocal`），Rust 侧不重算 `1-x`；
//   2. 关联顺序逐字照抄：`nv = ((leak*v + cur) + rec) - z*reset`；
//   3. 不复用 FMA；`phk` 用 `sum * recip`（池大小为 2 的幂时与 matmul 逐位相同）；
//   4. 状态必须跨段传递（`fat`、`f_run`、`gain` 都是状态）。
const MAGIC: u32 = 0x5153_3338; // "Q338"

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

fn main() {
    let a = std::fs::read("in.bin").expect("in.bin");
    assert_eq!(rd_u32(&a, 0), MAGIC, "magic 不符：跑错内核");

    let n = rd_u32(&a, 4) as usize;
    let b = rd_u32(&a, 8) as usize;
    let steps_in = rd_u32(&a, 12) as usize;
    let steps_sp = rd_u32(&a, 16) as usize;
    let vocab = rd_u32(&a, 20) as usize;
    let fan = rd_u32(&a, 24) as usize;
    let steps = steps_in + steps_sp;
    let bn = b * n;

    let mut o = 28;
    let gf = rd_f32(&a, o);
    o += 4;
    let f_target = rd_f32(&a, o) as f64;
    o += 4;
    let theta = rd_f32(&a, o);
    o += 4;
    let reset = rd_f32(&a, o);
    o += 4;
    let rr = rd_f32(&a, o);
    o += 4;
    let rho = rd_f32(&a, o);
    o += 4;
    let decay = rd_f32(&a, o);
    o += 4;
    let tgain = rd_f32(&a, o);
    o += 4;
    let fat_rho = rd_f32(&a, o);
    o += 4;
    let om_fat = rd_f32(&a, o); // 1.0-fat_rho 由 Python 算好（规则 1）
    o += 4;
    let pown = rd_f32(&a, o);
    o += 4;
    let pfat = rd_f32(&a, o);
    o += 4;
    let pcross = rd_f32(&a, o);
    o += 4;
    let glocal = rd_f32(&a, o);
    o += 4;
    let mut f_run = rd_f64(&a, o);
    o += 8;
    let scope_pool = rd_u32(&a, o) != 0;
    o += 4;
    let ref_mode = rd_u32(&a, o);
    o += 4;
    let gain_spont = rd_u32(&a, o) != 0;
    o += 4;
    let nidx_k = rd_u32(&a, o) as usize;
    o += 4;

    let leak = rv_f32(&a, o, n);
    o += n * 4;
    let mut v = rv_f32(&a, o, bn);
    o += bn * 4;
    let mut refc = rv_f32(&a, o, bn);
    o += bn * 4;
    let mut z: Vec<u8> = a[o..o + bn].to_vec();
    o += bn;
    let mut thr = rv_f32(&a, o, bn);
    o += bn * 4;
    let gain = rv_f32(&a, o, n);
    o += n * 4;
    let w_in = rv_f32(&a, o, vocab * n);
    o += vocab * n * 4;
    // hist 按**批次主序**：`hist[b_*steps_in + t]`
    let hist = rv_u32(&a, o, b * steps_in);
    o += b * steps_in * 4;
    let pace = rv_f32(&a, o, n);
    o += n * 4;
    let pre = rv_u32(&a, o, n * fan);
    o += n * fan * 4;
    let wrec = rv_f32(&a, o, n * fan);
    o += n * fan * 4;
    let pid = rv_u32(&a, o, n);
    o += n * 4;
    let nk = rd_u32(&a, o) as usize;
    o += 4;
    let mut fat = rv_f32(&a, o, b * nk);
    o += b * nk * 4;
    let nidx = rv_u32(&a, o, n * nidx_k);
    o += n * nidx_k * 4;

    assert_eq!(o, a.len(), "LAYOUT：头部解析到 {o}，文件 {}", a.len());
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
    // Python: counts.float().clamp(min=1.0) 后 `1.0 / counts`（f32 除法）
    let recip: Vec<f32> = pcnt.iter().map(|c| 1.0f32 / (*c as f32).max(1.0)).collect();

    let mut out = vec![0u8; steps * bn];
    let inv_bk = 1.0f32 / ((b * nk) as f32); // phi_g = phk.mean()：对 (B,K) 取均值
    for t in 0..steps {
        let is_in = t < steps_in;
        // `_loc_k`：输入期带 (f_run/f_target)，自发期不带（run_spont 的两个循环不同）
        let s_local = if glocal == 0.0 {
            0.0f32
        } else if is_in {
            (glocal as f64 * (f_run / f_target)) as f32
        } else {
            glocal
        };
        let s_field = (gf as f64 * (f_run / f_target)) as f32;

        // rec（B×N）
        let mut rec = vec![0.0f32; bn];
        for j in 0..fan {
            for i in 0..n {
                let w = wrec[i * fan + j];
                let src = pre[i * fan + j] as usize;
                for bb in 0..b {
                    rec[bb * n + i] += w * z[bb * n + src] as f32;
                }
            }
        }
        // 逐池平均 → phk (B,K)
        let mut psum = vec![0.0f32; b * nk];
        for bb in 0..b {
            for i in 0..n {
                psum[bb * nk + pid[i] as usize] += z[bb * n + i] as f32;
            }
        }
        let mut phk = vec![0.0f32; b * nk];
        for j in 0..b * nk {
            phk[j] = psum[j] * recip[j % nk];
        }
        if pfat > 0.0 || pcross > 0.0 {
            for j in 0..b * nk {
                fat[j] = fat_rho * fat[j] + om_fat * phk[j];
            }
        }
        // phi_g = phk.mean()：先按顺序累加，再除以 B*K
        let mut acc = 0.0f32;
        for j in 0..b * nk {
            acc += phk[j];
        }
        let phi_g = acc * inv_bk;
        let mut fsum = vec![0.0f32; b];
        for bb in 0..b {
            let mut s = 0.0f32;
            for k in 0..nk {
                s += fat[bb * nk + k];
            }
            fsum[bb] = s;
        }

        for bb in 0..b {
            let tok = if is_in { hist[bb * steps_in + t] as usize } else { 0 };
            for i in 0..n {
                let idx = bb * n + i;
                let fld = if scope_pool {
                    phk[bb * nk + pid[i] as usize]
                } else {
                    phi_g
                };
                let loc = if nidx_k > 0 {
                    let mut acc_i = 0.0f32;
                    for k in 0..nidx_k {
                        acc_i += z[bb * n + nidx[i * nidx_k + k] as usize] as f32;
                    }
                    acc_i / (nidx_k as f32)
                } else {
                    phi_g
                };
                let mut c = if is_in {
                    w_in[tok * n + i] * gain[i] - s_field * fld - s_local * loc
                } else {
                    let base = pace[i] - (gf as f32) * fld - s_local * loc;
                    if gain_spont {
                        base * gain[i]
                    } else {
                        base
                    }
                };
                if pfat > 0.0 {
                    c = c - pfat * fat[bb * nk + pid[i] as usize];
                }
                if pcross > 0.0 {
                    c = c - pcross * (fsum[bb] - fat[bb * nk + pid[i] as usize]);
                }
                if pown > 0.0 {
                    c = c - pown * phk[bb * nk + pid[i] as usize];
                }
                let nv = leak[i] * v[idx] + c + rec[idx] - z[idx] as f32 * reset;
                let fresh = if ref_mode == 1 {
                    if nv > (theta + thr[idx]) {
                        1.0f32
                    } else {
                        0.0f32
                    }
                } else {
                    // 逐位规则：除法形式（与 torch 的 `(nv-theta)/theta > 0` 同形）
                    if (nv - theta) / theta > 0.0f32 {
                        1.0f32
                    } else {
                        0.0f32
                    }
                };
                let nz = if refc[idx] > 0.0f32 { 0.0f32 } else { fresh };
                if ref_mode == 1 {
                    thr[idx] = decay * thr[idx] + tgain * nz;
                }
                refc[idx] = (refc[idx] + rr * nz - rho).clamp(0.0, rr);
                v[idx] = nv;
                z[idx] = if nz != 0.0 { 1 } else { 0 };
                out[t * bn + idx] = z[idx];
            }
        }
        // f_run：`float(z.mean())` —— 全体 (B,N) 的均值，再进 f64
        let mut zc = 0u32;
        for j in 0..bn {
            zc += z[j] as u32;
        }
        let m = (zc as f32) / (bn as f32);
        f_run = 0.9f64 * f_run + 0.1f64 * (m as f64);
    }

    let mut outb: Vec<u8> = Vec::new();
    outb.extend_from_slice(&(out.len() as u32).to_le_bytes());
    outb.extend_from_slice(&out);
    for x in &v {
        outb.extend_from_slice(&x.to_le_bytes());
    }
    for x in &refc {
        outb.extend_from_slice(&x.to_le_bytes());
    }
    for x in &thr {
        outb.extend_from_slice(&x.to_le_bytes());
    }
    outb.extend_from_slice(&f_run.to_le_bytes());
    outb.extend_from_slice(&(fat.len() as u32).to_le_bytes());
    for x in &fat {
        outb.extend_from_slice(&x.to_le_bytes());
    }
    std::fs::write("out.bin", outb).expect("out.bin");
}
