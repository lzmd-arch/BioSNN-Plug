// 语言层内核 v1：树的读出 = int8 量化权重 + 每行 scale 的 matvec + bias。
//
// 帧协议（`--stdio`）：
//   1 SETUP: u32 V, u32 D, i8 w[V*D], f32 scale[V], f32 bias[V]  → 回 u32 V（确认）
//   2 TICK : f32 r[D]                                            → 回 f32 scores[V]
//   3 BYE
//
// 只做数值：采样、温度、top-k 留在 Python（判据因此不依赖 RNG）。
use std::io::Read;

fn rd_u32(a: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(a[o..o + 4].try_into().unwrap())
}
fn rd_f32(a: &[u8], o: usize) -> f32 {
    f32::from_le_bytes(a[o..o + 4].try_into().unwrap())
}

struct Weights {
    v: usize,
    d: usize,
    w: Vec<i8>,
    scale: Vec<f32>,
    bias: Vec<f32>,
}

impl Weights {
    /// 每行：`Σ_d (w_q * scale) * r + bias`，4 路累加（不改数值意义上的顺序之外的任何东西：
    /// 量化读出本来就不要求逐位，只要求可复现）。
    fn row_score(&self, row: usize, r: &[f32]) -> f32 {
        let d = self.d;
        let base = row * d;
        let sc = self.scale[row];
        let w = &self.w[base..base + d];
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        let mut j = 0;
        while j + 4 <= d {
            a0 += (w[j] as f32 * sc) * r[j];
            a1 += (w[j + 1] as f32 * sc) * r[j + 1];
            a2 += (w[j + 2] as f32 * sc) * r[j + 2];
            a3 += (w[j + 3] as f32 * sc) * r[j + 3];
            j += 4;
        }
        while j < d {
            a0 += (w[j] as f32 * sc) * r[j];
            j += 1;
        }
        ((a0 + a1) + (a2 + a3)) + self.bias[row]
    }

    /// 多线程按行分块：每块彼此独立，结果按行写回（顺序与单线程一致）。
    fn scores(&self, r: &[f32], out: &mut Vec<f32>, threads: usize) {
        let v = self.v;
        out.resize(v, 0.0);
        let chunk = (v + threads - 1) / threads.max(1);
        let mut slices: Vec<&mut [f32]> = out.chunks_mut(chunk).collect();
        std::thread::scope(|s| {
            for (ti, part) in slices.iter_mut().enumerate() {
                let start = ti * chunk;
                let me = &*self;
                s.spawn(move || {
                    for (k, slot) in part.iter_mut().enumerate() {
                        *slot = me.row_score(start + k, r);
                    }
                });
            }
        });
    }
}

fn read_frame<R: Read>(r: &mut R) -> Option<Vec<u8>> {
    let mut hdr = [0u8; 4];
    if r.read_exact(&mut hdr).is_err() {
        return None;
    }
    let n = u32::from_le_bytes(hdr) as usize;
    let mut buf = vec![0u8; n];
    r.read_exact(&mut buf).expect("帧体不完整");
    Some(buf)
}

fn n_threads() -> usize {
    std::env::var("QS_LANG_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(4)
}

fn main() {
    use std::io::Write as _;
    let mut stdin = std::io::stdin().lock();
    let mut stdout = std::io::stdout().lock();
    let mut wts: Option<Weights> = None;
    let mut out: Vec<f32> = Vec::new();
    while let Some(frame) = read_frame(&mut stdin) {
        match frame[0] {
            1 => {
                let v = rd_u32(&frame, 1) as usize;
                let d = rd_u32(&frame, 5) as usize;
                let o = 9;
                let n_w = v * d;
                let w: Vec<i8> = frame[o..o + n_w].iter().map(|&x| x as i8).collect();
                let o2 = o + n_w;
                let scale: Vec<f32> = (0..v).map(|i| rd_f32(&frame, o2 + i * 4)).collect();
                let o3 = o2 + v * 4;
                let bias: Vec<f32> = (0..v).map(|i| rd_f32(&frame, o3 + i * 4)).collect();
                assert_eq!(o3 + v * 4, frame.len(), "SETUP 布局不符");
                wts = Some(Weights { v, d, w, scale, bias });
                stdout.write_all(&(v as u32).to_le_bytes()).unwrap();
            }
            2 => {
                let w = wts.as_ref().expect("TICK 之前没有 SETUP");
                let r: Vec<f32> = (0..w.d).map(|i| rd_f32(&frame, 1 + i * 4)).collect();
                w.scores(&r, &mut out, n_threads());
                let mut b: Vec<u8> = Vec::with_capacity(out.len() * 4);
                for x in &out {
                    b.extend_from_slice(&x.to_le_bytes());
                }
                stdout.write_all(&(b.len() as u32).to_le_bytes()).unwrap();
                stdout.write_all(&b).unwrap();
            }
            _ => break,
        }
        stdout.flush().unwrap();
    }
}
