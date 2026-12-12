//! The parts of Qwen3.8-Flash-Next (`general.architecture = qwen4exp`) that
//! Qwen3-Next does not have. The rest of the model (Gated DeltaNet, gated
//! attention, the mixture of experts) is shared and lives in `qwen3next`.
//!
//! - Hyper-connections: the residual is `count` parallel copies ("streams")
//!   of the hidden state instead of one. Before each block a learned gate
//!   blends the normalized streams into the block's input, and the block's
//!   output is added back to every stream with its own weight. A final blend
//!   takes the place of the output norm.
//! - PLE n-gram embeddings: on one layer, each token's last 2..n tokens are
//!   hashed into rows of a large table (the second GGUF file); the rows are
//!   gated by the streams and added to them through a short dilated
//!   convolution.
//!
//! Follows llama.cpp's `src/models/qwen4exp.cpp` and Hugging Face's
//! `modular_qwen4_exp.py`. The converter folds the `1 + w` of the RMSNorm
//! gains into the stored weights, so gains are applied as they are.

use super::qwen3next::{matmul_many, rms_norm, sigmoid, silu, take2, QMat};
use crate::metal::compute::dot_f32_lanes as dot;
use crate::model::dequant::dequantize_into;
use anyhow::{ensure, Result};

/// One hyper-connection module: blends the streams into a block input and
/// gives the weights for adding the block's output back to each stream.
pub(super) struct HyperMix<'a> {
    /// RMSNorm gains per stream, stream-major (`count × n_embd`).
    pub norm: Vec<f32>,
    /// `count·n_embd → low_rank`.
    pub down: QMat<'a>,
    /// `low_rank → count·n_embd`: the per-value gates of the blend.
    pub up: QMat<'a>,
    /// `count·n_embd → count`: the stream weights of the output. Absent for
    /// the final blend before the output projection.
    pub inject: Option<QMat<'a>>,
}

/// Shape of the hyper-connection residual.
#[derive(Debug, Clone, Copy)]
pub(super) struct Streams {
    pub count: usize,
    pub n_embd: usize,
    pub eps: f32,
}

impl Streams {
    pub fn width(&self) -> usize {
        self.count * self.n_embd
    }

    /// The residual at the start: `count` copies of each token's embedding.
    pub fn expand(&self, x: &[f32]) -> Vec<f32> {
        let mut out = Vec::with_capacity(x.len() * self.count);
        for tok in x.chunks_exact(self.n_embd) {
            for _ in 0..self.count {
                out.extend_from_slice(tok);
            }
        }
        out
    }

    /// RMSNorm of each stream on its own, with stream-major gains `w`.
    fn norm(&self, x: &mut [f32], w: &[f32]) {
        for tok in x.chunks_exact_mut(self.width()) {
            for (s, g) in tok
                .chunks_exact_mut(self.n_embd)
                .zip(w.chunks_exact(self.n_embd))
            {
                rms_norm(s, g, self.eps);
            }
        }
    }

    /// Blend the streams of `n` tokens (`x`: n × width). Returns the block
    /// inputs (n × n_embd) and, when the module has them, the output weights
    /// (n × count).
    pub fn mix(&self, m: &HyperMix, x: &[f32], n: usize) -> Result<(Vec<f32>, Vec<f32>)> {
        let (count, e, w) = (self.count, self.n_embd, self.width());
        ensure!(
            x.len() == n * w,
            "hyper-connection input has the wrong size"
        );
        let mut xn = x.to_vec();
        self.norm(&mut xn, &m.norm);
        let scale = 1.0 / count as f32;

        let mut jobs = vec![(m.down, xn.as_slice(), n)];
        if let Some(inject) = m.inject {
            jobs.push((inject, xn.as_slice(), n));
        }
        let mut outs = matmul_many(&jobs)?.into_iter();
        let mut lo = outs.next().expect("down projection");
        lo.iter_mut().for_each(|v| *v = silu(*v * scale));
        let gate = matmul_many(&[(m.up, &lo, n)])?.remove(0);

        let mut h = vec![0.0f32; n * e];
        for ((h, xn), gate) in h
            .chunks_exact_mut(e)
            .zip(xn.chunks_exact(w))
            .zip(gate.chunks_exact(w))
        {
            for (xs, gs) in xn.chunks_exact(e).zip(gate.chunks_exact(e)) {
                for ((h, &x), &g) in h.iter_mut().zip(xs).zip(gs) {
                    *h += x * sigmoid(g);
                }
            }
            h.iter_mut().for_each(|v| *v *= scale);
        }
        // Centred on 1: a zero injection is a plain residual add.
        let inject = outs
            .next()
            .map(|v| v.iter().map(|&v| 2.0 * sigmoid(v * scale)).collect())
            .unwrap_or_default();
        Ok((h, inject))
    }

    /// Add each token's block output (n × n_embd) to its streams, weighted
    /// per stream by `inject` (n × count).
    pub fn combine(&self, x: &mut [f32], out: &[f32], inject: &[f32]) {
        let (count, e) = (self.count, self.n_embd);
        for ((x, out), w) in x
            .chunks_exact_mut(self.width())
            .zip(out.chunks_exact(e))
            .zip(inject.chunks_exact(count))
        {
            for (xs, &w) in x.chunks_exact_mut(e).zip(w) {
                for (x, &o) in xs.iter_mut().zip(out) {
                    *x += w * o;
                }
            }
        }
    }
}

/// The hash that maps a token and its predecessors to n-gram table rows.
#[derive(Debug, Clone)]
pub struct NgramHash {
    /// Longest n-gram (3: bigrams and trigrams are hashed).
    pub ngram: usize,
    pub heads_per_ngram: usize,
    /// Ends a document: no n-gram reaches back across it.
    pub eos: u32,
    /// One odd multiplier per position in the n-gram.
    pub multipliers: Vec<u64>,
    /// Where each head's rows start in the table, and how many it has.
    pub offsets: Vec<u64>,
    pub vocab_sizes: Vec<u64>,
}

impl NgramHash {
    pub fn n_heads(&self) -> usize {
        (self.ngram - 1) * self.heads_per_ngram
    }

    /// Table rows for `token`, one per head, given the tokens before it
    /// (`prev`, oldest first, at least `ngram - 1` of them). A predecessor
    /// that is EOS, and everything before it, reads as EOS; the token's own
    /// EOS does not cut its context.
    pub fn rows(&self, token: u32, prev: &[u32]) -> Vec<u64> {
        let mut ctx = Vec::with_capacity(self.ngram);
        ctx.push(token as u64);
        let mut cut = false;
        for s in 1..self.ngram {
            let t = prev[prev.len() - s];
            cut = cut || t == self.eos;
            ctx.push(if cut { self.eos } else { t } as u64);
        }
        let mut rows = Vec::with_capacity(self.n_heads());
        for n in 2..=self.ngram {
            let mixed = (1..n).fold(ctx[0].wrapping_mul(self.multipliers[0]), |acc, j| {
                acc ^ ctx[j].wrapping_mul(self.multipliers[j])
            });
            for g in 0..self.heads_per_ngram {
                let h = (n - 2) * self.heads_per_ngram + g;
                rows.push(mixed % self.vocab_sizes[h] + self.offsets[h]);
            }
        }
        rows
    }
}

/// The PLE module of one layer.
pub(super) struct Ple<'a> {
    pub hash: NgramHash,
    /// The n-gram table, one row of `head_dim` values per hashed n-gram.
    pub table: QMat<'a>,
    /// `n_heads·head_dim → count·n_embd`.
    pub key: QMat<'a>,
    /// `n_heads·head_dim → n_embd`.
    pub value: QMat<'a>,
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub norm_conv: Vec<f32>,
    /// Depthwise conv weights, `kernel` per channel, oldest tap first.
    pub conv: Vec<f32>,
    pub kernel: usize,
}

/// The per-sequence state of the PLE module.
#[derive(Clone, Debug)]
pub(super) struct PleState {
    /// The last `ngram - 1` tokens, oldest first (EOS before the start).
    pub prev: Vec<u32>,
    /// The conv's past inputs, oldest first: `history() × count·n_embd`.
    pub conv: Vec<f32>,
}

impl Ple<'_> {
    /// Past conv inputs the module keeps: the taps reach back
    /// `(kernel - 1) · ngram` tokens.
    pub fn history(&self) -> usize {
        (self.kernel - 1) * self.hash.ngram
    }

    pub fn new_state(&self, width: usize) -> PleState {
        PleState {
            prev: vec![self.hash.eos; self.hash.ngram - 1],
            conv: vec![0.0; self.history() * width],
        }
    }

    /// Add the n-gram features of `tokens` to their streams (`x`: n × width).
    pub fn apply(
        &self,
        sh: &Streams,
        x: &mut [f32],
        tokens: &[u32],
        state: &mut PleState,
    ) -> Result<()> {
        let (n, e, w) = (tokens.len(), sh.n_embd, sh.width());
        let hd = self.table.cols;
        let dim = self.hash.n_heads() * hd;
        let rb = self.table.row_bytes();

        let mut emb = vec![0.0f32; n * dim];
        for (&tok, emb) in tokens.iter().zip(emb.chunks_exact_mut(dim)) {
            let rows = self.hash.rows(tok, &state.prev);
            state.prev.remove(0);
            state.prev.push(tok);
            for (&r, out) in rows.iter().zip(emb.chunks_exact_mut(hd)) {
                let r = r as usize;
                ensure!(r < self.table.rows, "n-gram row {r} is outside the table");
                dequantize_into(&self.table.data[r * rb..][..rb], self.table.dtype, out)?;
            }
        }
        let [mut key, value] = take2(matmul_many(&[(self.key, &emb, n), (self.value, &emb, n)])?);
        sh.norm(&mut key, &self.norm_key);
        let mut query = x.to_vec();
        sh.norm(&mut query, &self.norm_query);

        let hist = self.history();
        let k = self.kernel;
        let dil = self.hash.ngram;
        let inv_sqrt_e = 1.0 / (e as f32).sqrt();
        for t in 0..n {
            let (key, query, value) = (
                &key[t * w..][..w],
                &query[t * w..][..w],
                &value[t * e..][..e],
            );
            // Each stream gates the shared value by how well its key matches.
            let mut gated = vec![0.0f32; w];
            for s in 0..sh.count {
                let score = dot(&key[s * e..][..e], &query[s * e..][..e]) * inv_sqrt_e;
                let sign = if score > 0.0 {
                    1.0
                } else if score < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                let g = sigmoid(sign * score.abs().max(1e-6).sqrt());
                for (o, &v) in gated[s * e..][..e].iter_mut().zip(value) {
                    *o = g * v;
                }
            }
            let mut normed = gated.clone();
            sh.norm(&mut normed, &self.norm_conv);

            // Depthwise causal conv over every ngram-th past input, with SiLU.
            let x = &mut x[t * w..][..w];
            for c in 0..w {
                let wc = &self.conv[c * k..][..k];
                let mut acc = wc[k - 1] * normed[c];
                for (tap, &wt) in wc[..k - 1].iter().enumerate() {
                    let back = (k - 1 - tap) * dil;
                    acc += wt * state.conv[(hist - back) * w + c];
                }
                x[c] += gated[c] + silu(acc);
            }
            if hist > 0 {
                state.conv.copy_within(w.., 0);
                state.conv[(hist - 1) * w..].copy_from_slice(&normed);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::gguf::GgmlType;

    fn values(n: usize, seed: u64) -> Vec<f32> {
        (0..n as u64)
            .map(|i| {
                let h = (i.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ seed)
                    .rotate_left(23)
                    .wrapping_mul(0xBF58_476D_1CE4_E5B9);
                (h >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            })
            .collect()
    }

    /// An F32 matrix of `rows × cols` (row-major) borrowing `bytes`.
    fn f32_mat(bytes: &[u8], rows: usize, cols: usize) -> QMat<'_> {
        QMat {
            data: bytes,
            dtype: GgmlType::F32,
            rows,
            cols,
        }
    }

    fn to_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn matvec(w: &[f32], x: &[f32]) -> Vec<f32> {
        w.chunks_exact(x.len())
            .map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum())
            .collect()
    }

    /// RMSNorm of each `group` values with gains `g`, written out plainly.
    fn grouped_norm(x: &[f32], g: &[f32], group: usize, eps: f32) -> Vec<f32> {
        let mut out = Vec::with_capacity(x.len());
        for (xs, gs) in x.chunks_exact(group).zip(g.chunks_exact(group)) {
            let ms = xs.iter().map(|v| v * v).sum::<f32>() / group as f32;
            let inv = 1.0 / (ms + eps).sqrt();
            out.extend(xs.iter().zip(gs).map(|(v, g)| v * inv * g));
        }
        out
    }

    fn assert_close(got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() <= 1e-4 * (1.0 + w.abs()),
                "at {i}: {g} vs {w}"
            );
        }
    }

    /// `Streams::mix` and `combine` against Hugging Face's
    /// `Qwen4ExpTextGatedResidual` written out for one token.
    #[test]
    fn test_hyper_mix_matches_reference() {
        let sh = Streams {
            count: 3,
            n_embd: 8,
            eps: 1e-6,
        };
        let (w, rank) = (sh.width(), 4);
        let norm: Vec<f32> = values(w, 1).iter().map(|v| 1.0 + 0.3 * v).collect();
        let (down, up, inject) = (values(rank * w, 2), values(w * rank, 3), values(3 * w, 4));
        let (db, ub, ib) = (to_bytes(&down), to_bytes(&up), to_bytes(&inject));
        let m = HyperMix {
            norm: norm.clone(),
            down: f32_mat(&db, rank, w),
            up: f32_mat(&ub, w, rank),
            inject: Some(f32_mat(&ib, 3, w)),
        };
        let x: Vec<f32> = values(2 * w, 5).iter().map(|v| 3.0 * v).collect();
        let (h, inj) = sh.mix(&m, &x, 2).unwrap();

        for t in 0..2 {
            let xt = &x[t * w..][..w];
            // hyper_input_normed = hc_norm(hyper_input)
            let xn = grouped_norm(xt, &norm, 8, 1e-6);
            // input_mix_weight = sigmoid(up(silu(down(xn) / hc)))
            let lo: Vec<f32> = matvec(&down, &xn).iter().map(|&v| silu(v / 3.0)).collect();
            let mixw: Vec<f32> = matvec(&up, &lo).iter().map(|&v| sigmoid(v)).collect();
            // mixed_input = (input_mix_weight * xn).mean over the streams
            let want: Vec<f32> = (0..8)
                .map(|i| (0..3).map(|s| mixw[s * 8 + i] * xn[s * 8 + i]).sum::<f32>() / 3.0)
                .collect();
            assert_close(&h[t * 8..][..8], &want);
            // injection_weights = 2 * sigmoid(inject(xn) / hc)
            let want_inj: Vec<f32> = matvec(&inject, &xn)
                .iter()
                .map(|&v| 2.0 * sigmoid(v / 3.0))
                .collect();
            assert_close(&inj[t * 3..][..3], &want_inj);
        }

        // hidden = hyper_input + (block_out ⊗ injection_weights).flatten()
        let out = values(16, 6);
        let mut y = x.clone();
        sh.combine(&mut y, &out, &inj);
        for t in 0..2 {
            for s in 0..3 {
                for i in 0..8 {
                    let at = t * w + s * 8 + i;
                    let want = x[at] + out[t * 8 + i] * inj[t * 3 + s];
                    assert!((y[at] - want).abs() < 1e-5);
                }
            }
        }
    }

    /// `Ple::apply`, run token by token with its conv history, against the
    /// Hugging Face `Qwen4ExpTextPLELayer` over the whole sequence at once:
    /// a dilated depthwise causal conv with zero padding at the start.
    #[test]
    fn test_ple_matches_whole_sequence_reference() {
        let sh = Streams {
            count: 2,
            n_embd: 8,
            eps: 1e-6,
        };
        let (e, w) = (sh.n_embd, sh.width());
        let hash = NgramHash {
            ngram: 3,
            heads_per_ngram: 2,
            eos: 2,
            multipliers: vec![40503, 2654435761, 97],
            offsets: vec![0, 7, 18, 31],
            vocab_sizes: vec![7, 11, 13, 17],
        };
        let hd = 2; // 4 heads × 2 = 8 = embedding dim
        let kernel = 3;
        let table = values(48 * hd, 10);
        let (key, value) = (values(w * 8, 11), values(e * 8, 12));
        let gains = |seed| -> Vec<f32> { values(w, seed).iter().map(|v| 1.0 + 0.3 * v).collect() };
        let (nk, nq, nc) = (gains(13), gains(14), gains(15));
        let conv = values(w * kernel, 16);
        let (tb, kb, vb) = (to_bytes(&table), to_bytes(&key), to_bytes(&value));
        let ple = Ple {
            hash: hash.clone(),
            table: f32_mat(&tb, 48, hd),
            key: f32_mat(&kb, w, 8),
            value: f32_mat(&vb, e, 8),
            norm_key: nk.clone(),
            norm_query: nq.clone(),
            norm_conv: nc.clone(),
            conv: conv.clone(),
            kernel,
        };

        let tokens = [5u32, 9, 2, 14, 3, 3, 30, 1, 8, 2, 6];
        let n = tokens.len();
        let x0: Vec<f32> = values(n * w, 17).iter().map(|v| 2.0 * v).collect();

        // Reference over the whole sequence.
        let mut prev = vec![hash.eos; 2];
        let mut gated_all = Vec::new();
        let mut normed_all = Vec::new();
        for (t, &tok) in tokens.iter().enumerate() {
            let rows = hash.rows(tok, &prev);
            prev.remove(0);
            prev.push(tok);
            let emb: Vec<f32> = rows
                .iter()
                .flat_map(|&r| table[r as usize * hd..][..hd].to_vec())
                .collect();
            let k = grouped_norm(&matvec(&key, &emb), &nk, e, 1e-6);
            let v = matvec(&value, &emb);
            let q = grouped_norm(&x0[t * w..][..w], &nq, e, 1e-6);
            let mut gated = vec![0.0; w];
            for s in 0..2 {
                let g: f32 =
                    (0..e).map(|i| k[s * e + i] * q[s * e + i]).sum::<f32>() / (e as f32).sqrt();
                let g = g.signum() * g.abs().max(1e-6).sqrt();
                for i in 0..e {
                    gated[s * e + i] = sigmoid(g) * v[i];
                }
            }
            normed_all.push(grouped_norm(&gated, &nc, e, 1e-6));
            gated_all.push(gated);
        }
        let mut want = x0.clone();
        for t in 0..n {
            for c in 0..w {
                let mut acc = 0.0;
                for tap in 0..kernel {
                    let back = (kernel - 1 - tap) * hash.ngram;
                    if t >= back {
                        acc += conv[c * kernel + tap] * normed_all[t - back][c];
                    }
                }
                want[t * w + c] += gated_all[t][c] + silu(acc);
            }
        }

        // Streaming, split into chunks.
        for split in [1, 4, 7] {
            let mut x = x0.clone();
            let mut st = ple.new_state(w);
            let (a, b) = x.split_at_mut(split * w);
            ple.apply(&sh, a, &tokens[..split], &mut st).unwrap();
            ple.apply(&sh, b, &tokens[split..], &mut st).unwrap();
            assert_close(&x, &want);
        }
    }

    /// The constants of the Qwen3.8-Flash-Next GGUF.
    fn flash_next_hash() -> NgramHash {
        NgramHash {
            ngram: 3,
            heads_per_ngram: 8,
            eos: 248044,
            multipliers: vec![23703573157769, 20109073645365, 8052911324071],
            offsets: vec![
                0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297,
                160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114,
                300001275,
            ],
            vocab_sizes: vec![
                20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
                20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171,
            ],
        }
    }

    /// Rows for each token of `seq`, starting a sequence, as `Ple::apply` walks it.
    fn rows_along(h: &NgramHash, seq: &[u32]) -> Vec<Vec<u64>> {
        let mut prev = vec![h.eos; h.ngram - 1];
        seq.iter()
            .map(|&t| {
                let r = h.rows(t, &prev);
                prev.remove(0);
                prev.push(t);
                r
            })
            .collect()
    }

    #[test]
    fn test_ngram_rows_match_reference_hash() {
        // Expected rows from a plain-Python port of the Hugging Face
        // `Qwen4ExpTextNGramEmbedding` id computation (shift right ignoring
        // EOS, xor of token × multiplier, remainder per head, plus offset).
        let h = flash_next_hash();
        let got = rows_along(&h, &[9707, 11, 1879]);
        let want: [[u64; 16]; 3] = [
            [
                16410909, 39682429, 55103279, 60931720, 87006904, 116506179, 131512017, 152932897,
                169641436, 182022480, 209277433, 237891023, 256841529, 277007269, 290665954,
                300984276,
            ],
            [
                18158303, 36390029, 45652312, 70783524, 98191154, 114024957, 127804916, 159566246,
                175132467, 192583600, 217919476, 237199054, 259336807, 261799367, 289359313,
                307699687,
            ],
            [
                6380558, 26411572, 56460672, 78566983, 94693008, 106742196, 124822692, 148942556,
                164226950, 190352573, 210933682, 238908951, 242182004, 265475238, 299910982,
                312121804,
            ],
        ];
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(g.as_slice(), w.as_slice());
        }

        // EOS inside the sequence resets the n-grams after it.
        let eos = h.eos;
        let got = rows_along(&h, &[1, eos, 2, 3, eos]);
        let want: [[u64; 16]; 5] = [
            [
                16121432, 28938500, 59087997, 73487090, 81148277, 104500129, 120276032, 149373875,
                176283436, 184305849, 216528839, 231080079, 257961536, 266068568, 289043455,
                305959965,
            ],
            [
                2760535, 21194529, 54821219, 66837341, 96008662, 113339850, 120218497, 157703057,
                168406994, 185107469, 219451979, 237849981, 246295160, 275701920, 292384545,
                317399567,
            ],
            [
                557681, 34951092, 45888726, 61391243, 89998281, 113665401, 129914206, 159642585,
                174754477, 190524023, 208451907, 222160281, 242915276, 264896005, 285828740,
                312534661,
            ],
            [
                14605717, 24410875, 49313567, 72177428, 86060820, 104022010, 130963819, 146886202,
                165072300, 195686070, 213219648, 231243893, 250325810, 269767253, 296327789,
                309728713,
            ],
            [
                1040936, 20493796, 54629949, 79359381, 85142054, 114677089, 129861487, 151753631,
                160770146, 187379937, 207108329, 229509886, 243927029, 279402641, 291463027,
                313528485,
            ],
        ];
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(g.as_slice(), w.as_slice());
        }
    }

    #[test]
    fn test_ngram_rows_cut_at_eos() {
        let h = flash_next_hash();
        let eos = h.eos;
        // A predecessor EOS hides everything before it.
        assert_eq!(h.rows(5, &[7, eos]), h.rows(5, &[eos, eos]));
        assert_eq!(h.rows(5, &[eos, 9]), h.rows(5, &[eos, 9]));
        assert_ne!(h.rows(5, &[7, 9]), h.rows(5, &[eos, 9]));
        // Bigram heads only see the last predecessor.
        assert_eq!(h.rows(5, &[7, 9])[..8], h.rows(5, &[8, 9])[..8]);
        assert_ne!(h.rows(5, &[7, 9])[8..], h.rows(5, &[8, 9])[8..]);
    }
}
