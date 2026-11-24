// 步进内核 v4（P3.7 前向段）：照 `run_spont` 的表达式顺序与常数，输入期 + 自发期。
// 不做 exp（增益更新留 Python），不做 STDP/归一化，不碰档案。
//
// 逐位规则（承接 P3.2/P3.5）：常数由头部给、关联顺序逐字照抄、不复用 FMA、phk 用 sum*recip。
const MAGIC: u32 = 0x5153_3337; // "Q337"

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
    let steps_in = rd_u32(&a, 8) as usize;
    let steps_sp = rd_u32(&a, 12) as usize;
    let vocab = rd_u32(&a, 16) as usize;
    let fan = rd_u32(&a, 20) as usize;
    let steps = steps_in + steps_sp;

    let mut o = 24;
    let gf = rd_f32(&a, o); o += 4;
    let f_target = rd_f32(&a, o) as f64; o += 4;
    let theta = rd_f32(&a, o); o += 4;
    let reset = rd_f32(&a, o); o += 4;
    let rr = rd_f32(&a, o); o += 4;
    let rho = rd_f32(&a, o); o += 4;
    let decay = rd_f32(&a, o); o += 4;
    let tgain = rd_f32(&a, o); o += 4;
    let fat_rho = rd_f32(&a, o); o += 4;
    let om_fat = rd_f32(&a, o); o += 4; // 1.0-fat_rho 由 Python 算好（规则 2：常数同形）
    let pown = rd_f32(&a, o); o += 4;
    let pfat = rd_f32(&a, o); o += 4;
    let pcross = rd_f32(&a, o); o += 4;
    // 局部场：`field_radius >= L` 时 `loc == phi_g`（标量），所以只是一项标量增益
    let glocal = rd_f32(&a, o); o += 4;
    let mut f_run = rd_f64(&a, o); o += 8;
    let scope_pool = rd_u32(&a, o) != 0; o += 4;
    let ref_mode = rd_u32(&a, o); o += 4;
    let gain_spont = rd_u32(&a, o) != 0; o += 4;

    let leak = rv_f32(&a, o, n); o += n * 4;
    let mut v = rv_f32(&a, o, n); o += n * 4;
    let mut refc = rv_f32(&a, o, n); o += n * 4;
    let mut z: Vec<u8> = a[o..o + n].to_vec(); o += n;
    let mut thr = rv_f32(&a, o, n); o += n * 4;
    let gain = rv_f32(&a, o, n); o += n * 4;
    let w_in = rv_f32(&a, o, vocab * n); o += vocab * n * 4;
    let hist = rv_u32(&a, o, steps_in); o += steps_in * 4;
    let pace = rv_f32(&a, o, n); o += n * 4;
    let pre = rv_u32(&a, o, n * fan); o += n * fan * 4;
    let wrec = rv_f32(&a, o, n * fan); o += n * fan * 4;
    let pid = rv_u32(&a, o, n); o += n * 4;
    let nk_in = rd_u32(&a, o) as usize; o += 4;
    let mut fat = rv_f32(&a, o, nk_in); o += nk_in * 4;

    assert_eq!(o, a.len(), "LAYOUT：头部解析到 {o}，文件 {}", a.len());

    let nk = nk_in;
    assert_eq!(
        pid.iter().max().map(|m| *m as usize + 1).unwrap_or(1),
        nk,
        "池号与 fat 长度不一致"
    );
    let mut pcnt = vec![0u32; nk];
    for &k in pid.iter() {
        pcnt[k as usize] += 1;
    }
    // Python: counts.float().clamp(min=1.0) 后 `1.0 / counts`（f32 除法）
    let recip: Vec<f32> = pcnt.iter().map(|c| 1.0f32 / (*c as f32).max(1.0)).collect();
    let fanv = fan;

    let mut out = vec![0u8; steps * n];
    for t in 0..steps {
        // rec = Σ_j z[pre[i,j]] * wrec[i,j]
        let mut rec = vec![0.0f32; n];
        for j in 0..fanv {
            for i in 0..n {
                rec[i] += wrec[i * fanv + j] * z[pre[i * fanv + j] as usize] as f32;
            }
        }
        // phk：sum * recip（池大小取 2 的幂时与 matmul 逐位相同）
        let mut psum_f = vec![0.0f32; nk];
        for i in 0..n {
            psum_f[pid[i] as usize] += z[i] as f32;
        }
        let mut phk = vec![0.0f32; nk];
        for k in 0..nk {
            phk[k] = psum_f[k] * recip[k];
        }
        // 池疲劳只在开用时更新（与 run_spont 的守卫一致）
        if pfat > 0.0 || pcross > 0.0 {
            for k in 0..nk {
                fat[k] = fat_rho * fat[k] + om_fat * phk[k];
            }
        }
        // phi_g = phk.mean()
        let mut acc = 0.0f32;
        for k in 0..nk {
            acc += phk[k];
        }
        let phi_g = acc / (nk as f32);
        let mut fsum = 0.0f32;
        for k in 0..nk {
            fsum += fat[k];
        }
        let is_in = t < steps_in;
        let tok = if is_in { hist[t] as usize } else { 0 };
        // (f_run / f_target) 在 f64 里算，再降到 f32（与 torch 的"标量先算后降型"同形）
        let s_field = (gf as f64 * (f_run / f_target)) as f32;
        // `_loc_k`：输入期带 (f_run/f_target)，自发期不带（run_spont 的两个循环不同）
        let s_local = if glocal == 0.0 {
            0.0f32
        } else if is_in {
            (glocal as f64 * (f_run / f_target)) as f32
        } else {
            glocal
        };
        for i in 0..n {
            let fld = if scope_pool { phk[pid[i] as usize] } else { phi_g };
            let mut c = if is_in {
                w_in[tok * n + i] * gain[i] - s_field * fld - s_local * phi_g
            } else {
                let base = pace[i] - (gf as f32) * fld - s_local * phi_g;
                // `eta_gain >= 0` 时自发期的 cur 也乘增益（run_spont 的原序：先 cur，再乘）
                if gain_spont { base * gain[i] } else { base }
            };
            if pfat > 0.0 {
                c = c - pfat * fat[pid[i] as usize];
            }
            if pcross > 0.0 {
                c = c - pcross * (fsum - fat[pid[i] as usize]);
            }
            if pown > 0.0 {
                c = c - pown * phk[pid[i] as usize];
            }
            let nv = leak[i] * v[i] + c + rec[i] - z[i] as f32 * reset;
            let fresh = if ref_mode == 1 {
                if nv > (theta + thr[i]) { 1.0f32 } else { 0.0f32 }
            } else {
                // 逐位规则：除法形式（与 torch 的 `(nv-theta)/theta > 0` 同形）
                if (nv - theta) / theta > 0.0f32 { 1.0f32 } else { 0.0f32 }
            };
            let nz = if refc[i] > 0.0f32 { 0.0f32 } else { fresh };
            if ref_mode == 1 {
                thr[i] = decay * thr[i] + tgain * nz;
            }
            refc[i] = (refc[i] + rr * nz - rho).clamp(0.0, rr);
            v[i] = nv;
            z[i] = if nz != 0.0 { 1 } else { 0 };
            out[t * n + i] = z[i];
        }
        // f_run 是 Python float（f64）：分两步，先 f32 mean 再 f64 加权
        let mut zc = 0u32;
        for i in 0..n {
            zc += z[i] as u32;
        }
        let m = (zc as f32) / (n as f32);
        f_run = 0.9f64 * f_run + 0.1f64 * (m as f64);
    }

    let mut b: Vec<u8> = Vec::new();
    b.extend_from_slice(&(out.len() as u32).to_le_bytes());
    b.extend_from_slice(&out);
    for x in &v {
        b.extend_from_slice(&x.to_le_bytes());
    }
    for x in &refc {
        b.extend_from_slice(&x.to_le_bytes());
    }
    for x in &thr {
        b.extend_from_slice(&x.to_le_bytes());
    }
    b.extend_from_slice(&f_run.to_le_bytes());
    b.extend_from_slice(&(fat.len() as u32).to_le_bytes());
    for x in &fat {
        b.extend_from_slice(&x.to_le_bytes());
    }
    std::fs::write("out.bin", b).expect("out.bin");
}
