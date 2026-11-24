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
    nidx_k: usize,
    leak: Vec<f32>,
    pace: Vec<f32>,
    w_in: Vec<f32>,
    pre: Vec<u32>,
    wrec: Vec<f32>,
    pid: Vec<u32>,
    nk: usize,
    recip: Vec<f32>,
    nidx: Vec<u32>,
    gain: Vec<f32>,
    v: Vec<f32>,
    refc: Vec<f32>,
    z: Vec<u8>,
    thr: Vec<f32>,
    fat: Vec<f32>,
    // 复用缓冲：避免每步分配
    rec: Vec<f32>,
    psum: Vec<f32>,
    phk: Vec<f32>,
    fsum: Vec<f32>,
}

impl Session {
    fn from_blob(a: &[u8]) -> Session {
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
        let w_in = rv_f32(a, o, vocab * n);
        o += vocab * n * 4;
        // hist（批次主序）这段的偏移由调用方按同一公式算
        let steps_in = rd_u32(a, 12) as usize;
        o += b * steps_in * 4;
        let pace = rv_f32(a, o, n);
        o += n * 4;
        let pre = rv_u32(a, o, n * fan);
        o += n * fan * 4;
        let wrec = rv_f32(a, o, n * fan);
        o += n * fan * 4;
        let pid = rv_u32(a, o, n);
        o += n * 4;
        let nk = rd_u32(a, o) as usize;
        o += 4;
        let fat = rv_f32(a, o, b * nk);
        o += b * nk * 4;
        let nidx = rv_u32(a, o, n * nidx_k);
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
        let recip: Vec<f32> = pcnt.iter().map(|c| 1.0f32 / (*c as f32).max(1.0)).collect();
        Session {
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
            nidx_k,
            leak,
            pace,
            w_in,
            pre,
            wrec,
            pid,
            nk,
            recip,
            nidx,
            gain,
            v,
            refc,
            z,
            thr,
            fat,
            rec: vec![0.0; bn],
            psum: vec![0.0; b * nk],
            phk: vec![0.0; b * nk],
            fsum: vec![0.0; b],
        }
    }

    /// 跑 `steps_in + steps_sp` 步，把 `snaps`（B*N 每步）追加到 `out`。
    fn run(&mut self, steps_in: usize, steps_sp: usize, hist: &[u32], out: &mut Vec<u8>) {
        let (n, b, bn) = (self.n, self.b, self.bn);
        let steps = steps_in + steps_sp;
        let inv_bk = 1.0f32 / ((b * self.nk) as f32);
        for t in 0..steps {
            let is_in = t < steps_in;
            // `_loc_k`：输入期带 (f_run/f_target)，自发期不带（run_spont 的两个循环不同）
            let s_local = if self.glocal == 0.0 {
                0.0f32
            } else if is_in {
                (self.glocal * (self.f_run / self.f_target)) as f32
            } else {
                self.glocal as f32
            };
            let s_field = (self.gf * (self.f_run / self.f_target)) as f32;

            for x in self.rec.iter_mut() {
                *x = 0.0;
            }
            for j in 0..self.fan {
                for i in 0..n {
                    let w = self.wrec[i * self.fan + j];
                    let src = self.pre[i * self.fan + j] as usize;
                    for bb in 0..b {
                        self.rec[bb * n + i] += w * self.z[bb * n + src] as f32;
                    }
                }
            }
            for x in self.psum.iter_mut() {
                *x = 0.0;
            }
            for bb in 0..b {
                for i in 0..n {
                    self.psum[bb * self.nk + self.pid[i] as usize] += self.z[bb * n + i] as f32;
                }
            }
            for j in 0..b * self.nk {
                self.phk[j] = self.psum[j] * self.recip[j % self.nk];
            }
            if self.pfat > 0.0 || self.pcross > 0.0 {
                for j in 0..b * self.nk {
                    self.fat[j] = self.fat_rho * self.fat[j] + self.om_fat * self.phk[j];
                }
            }
            let mut acc = 0.0f32;
            for j in 0..b * self.nk {
                acc += self.phk[j];
            }
            let phi_g = acc * inv_bk;
            for bb in 0..b {
                let mut s = 0.0f32;
                for k in 0..self.nk {
                    s += self.fat[bb * self.nk + k];
                }
                self.fsum[bb] = s;
            }

            for bb in 0..b {
                let tok = if is_in { hist[bb * steps_in + t] as usize } else { 0 };
                for i in 0..n {
                    let idx = bb * n + i;
                    let fld = if self.scope_pool {
                        self.phk[bb * self.nk + self.pid[i] as usize]
                    } else {
                        phi_g
                    };
                    let loc = if self.nidx_k > 0 {
                        let mut acc_i = 0.0f32;
                        for k in 0..self.nidx_k {
                            acc_i += self.z[bb * n + self.nidx[i * self.nidx_k + k] as usize] as f32;
                        }
                        acc_i / (self.nidx_k as f32)
                    } else {
                        phi_g
                    };
                    let mut c = if is_in {
                        self.w_in[tok * n + i] * self.gain[i] - s_field * fld - s_local * loc
                    } else {
                        let base = self.pace[i] - (self.gf as f32) * fld - s_local * loc;
                        if self.gain_spont {
                            base * self.gain[i]
                        } else {
                            base
                        }
                    };
                    if self.pfat > 0.0 {
                        c = c - self.pfat * self.fat[bb * self.nk + self.pid[i] as usize];
                    }
                    if self.pcross > 0.0 {
                        c = c
                            - self.pcross
                                * (self.fsum[bb] - self.fat[bb * self.nk + self.pid[i] as usize]);
                    }
                    if self.pown > 0.0 {
                        c = c - self.pown * self.phk[bb * self.nk + self.pid[i] as usize];
                    }
                    let nv = self.leak[i] * self.v[idx] + c + self.rec[idx]
                        - self.z[idx] as f32 * self.reset;
                    let fresh = if self.ref_mode == 1 {
                        if nv > (self.theta + self.thr[idx]) {
                            1.0f32
                        } else {
                            0.0f32
                        }
                    } else if (nv - self.theta) / self.theta > 0.0f32 {
                        1.0f32
                    } else {
                        0.0f32
                    };
                    let nz = if self.refc[idx] > 0.0f32 { 0.0f32 } else { fresh };
                    if self.ref_mode == 1 {
                        self.thr[idx] = self.decay * self.thr[idx] + self.tgain * nz;
                    }
                    self.refc[idx] = (self.refc[idx] + self.rr * nz - self.rho).clamp(0.0, self.rr);
                    self.v[idx] = nv;
                    self.z[idx] = if nz != 0.0 { 1 } else { 0 };
                    out.push(self.z[idx]);
                }
            }
            let mut zc = 0u32;
            for j in 0..bn {
                zc += self.z[j] as u32;
            }
            let m = (zc as f32) / (bn as f32);
            self.f_run = 0.9f64 * self.f_run + 0.1f64 * (m as f64);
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
    }
}

/// hist 在 blob 里的偏移（按 §一 的布局）
fn hist_offset(a: &[u8]) -> usize {
    let n = rd_u32(a, 4) as usize;
    let b = rd_u32(a, 8) as usize;
    let vocab = rd_u32(a, 20) as usize;
    let bn = b * n;
    // leak(n) + v/ref/thr(3×bn) + z(bn) + gain(n) + w_in(vocab×n)
    // 头：7×u32(28) + 3×f64(24) + 11×f32(44) + f64(8) + 4×u32(16) = 120
    120 + n * 4 + bn * 4 * 3 + bn + n * 4 + vocab * n * 4
}

/// 一次进、一次出（含状态），并**把跑完的会话交回去**（常驻模式要接着用它）。
fn run_blob(a: &[u8]) -> (Vec<u8>, Session) {
    let n = rd_u32(a, 4) as usize;
    let b = rd_u32(a, 8) as usize;
    let steps_in = rd_u32(a, 12) as usize;
    let steps_sp = rd_u32(a, 16) as usize;
    let hist = rv_u32(a, hist_offset(a), b * steps_in);
    let mut s = Session::from_blob(a);
    let mut out = Vec::with_capacity((steps_in + steps_sp) * b * n + 16);
    let sn = ((steps_in + steps_sp) * b * n) as u32;
    out.extend_from_slice(&sn.to_le_bytes());
    s.run(steps_in, steps_sp, &hist, &mut out);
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
                s.gain = rv_f32(&frame, 17, s.n);
                let hist = rv_u32(&frame, 17 + s.n * 4, s.b * steps_in);
                let snaps_len = ((steps_in + steps_sp) * s.bn) as u32;
                let mut out = Vec::with_capacity(snaps_len as usize + 12);
                out.extend_from_slice(&snaps_len.to_le_bytes());
                s.run(steps_in, steps_sp, &hist, &mut out);
                out.extend_from_slice(&s.f_run.to_le_bytes());
                out.extend_from_slice(&(s.fat.len() as u32).to_le_bytes());
                for x in &s.fat {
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
