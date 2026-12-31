//! Backend-dispatched Vision Transformer (ViT) hot-path kernels in `hanzo-ml`.
//!
//! Dispatches fused ViT operators to:
//! - **Metal**: canonical `hanzo-kernel` DSL `.metal` artifacts via `MetalDevice::dispatch_dsl_bindings`.
//! - **WGPU (DX12 / Vulkan / WebGPU / Metal)**: zero-shared-memory WGSL compute shaders via `WgpuStorage`.
//! - **CPU**: Rayon-parallel cache-friendly single-pass f32 kernels.
//!
//! Returns `Ok(None)` when autograd is active or dtype/device is outside the fused fast path so
//! callers (`hanzo-nn::vision`) seamlessly fall back to differentiable composite ops.

#![allow(unused_variables, dead_code)]

#[cfg(any(feature = "metal", feature = "wgpu"))]
use crate::op::BackpropOp;
#[cfg(any(feature = "metal", feature = "wgpu"))]
use crate::Shape;
use crate::{CpuStorage, DType, Device, Result, Storage, Tensor};
use rayon::prelude::*;

fn ensure_contig(t: &Tensor) -> Result<Tensor> {
    if t.is_contiguous() {
        Ok(t.clone())
    } else {
        t.contiguous()
    }
}

/// Fused Vision M-RoPE / 2D Vision RoPE on packed `q: [total_tokens, n_q_heads, d]` and
/// `k: [total_tokens, n_kv_heads, d]` using `[total_tokens, d/2]` `cos`/`sin`.
pub fn try_vision_mrope_qk(
    q: &Tensor,
    k: &Tensor,
    cos: &Tensor,
    sin: &Tensor,
    interleaved_pairs: bool,
) -> Result<Option<(Tensor, Tensor)>> {
    if crate::autograd_live::blocked(&[q, k, cos, sin]) {
        return Ok(None);
    }
    if q.dtype() != DType::F32
        || k.dtype() != DType::F32
        || cos.dtype() != DType::F32
        || sin.dtype() != DType::F32
    {
        return Ok(None);
    }
    let (total_tokens, n_q_heads, d) = q.dims3()?;
    let (kt, n_kv_heads, kd) = k.dims3()?;
    let (ct, cd) = cos.dims2()?;
    let (st, sd) = sin.dims2()?;
    if kt != total_tokens || kd != d || d % 2 != 0 || ct != total_tokens || st != total_tokens || cd != d / 2 || sd != d / 2 {
        return Ok(None);
    }
    if total_tokens == 0 {
        return Ok(Some((q.clone(), k.clone())));
    }

    let qc = ensure_contig(q)?;
    let kc = ensure_contig(k)?;
    let cc = ensure_contig(cos)?;
    let sc = ensure_contig(sin)?;

    match qc.device() {
        Device::Cpu => {
            let (qs, ql) = qc.storage_and_layout();
            let (ks, kl) = kc.storage_and_layout();
            let (cs, cl) = cc.storage_and_layout();
            let (ss, sl) = sc.storage_and_layout();
            let (Storage::Cpu(CpuStorage::F32(qv)), Storage::Cpu(CpuStorage::F32(kv)), Storage::Cpu(CpuStorage::F32(cv)), Storage::Cpu(CpuStorage::F32(sv))) =
                (&*qs, &*ks, &*cs, &*ss)
            else {
                return Ok(None);
            };
            let qv = &qv[ql.start_offset()..ql.start_offset() + total_tokens * n_q_heads * d];
            let kv = &kv[kl.start_offset()..kl.start_offset() + total_tokens * n_kv_heads * d];
            let cv = &cv[cl.start_offset()..cl.start_offset() + total_tokens * (d / 2)];
            let sv = &sv[sl.start_offset()..sl.start_offset() + total_tokens * (d / 2)];
            let d2 = d / 2;

            let mut q_out = vec![0.0f32; qv.len()];
            let mut k_out = vec![0.0f32; kv.len()];
            q_out
                .par_chunks_mut(n_q_heads * d)
                .enumerate()
                .for_each(|(tok, q_tok_out)| {
                    let cb = tok * d2;
                    let c_row = &cv[cb..cb + d2];
                    let s_row = &sv[cb..cb + d2];
                    let q_tok_in = &qv[tok * n_q_heads * d..(tok + 1) * n_q_heads * d];
                    for h in 0..n_q_heads {
                        let qi = &q_tok_in[h * d..(h + 1) * d];
                        let qo = &mut q_tok_out[h * d..(h + 1) * d];
                        if interleaved_pairs {
                            for j in 0..d2 {
                                let (a, b, c, s) = (qi[2 * j], qi[2 * j + 1], c_row[j], s_row[j]);
                                qo[2 * j] = a * c - b * s;
                                qo[2 * j + 1] = a * s + b * c;
                            }
                        } else {
                            for j in 0..d2 {
                                let (a, b, c, s) = (qi[j], qi[j + d2], c_row[j], s_row[j]);
                                qo[j] = a * c - b * s;
                                qo[j + d2] = a * s + b * c;
                            }
                        }
                    }
                });
            k_out
                .par_chunks_mut(n_kv_heads * d)
                .enumerate()
                .for_each(|(tok, k_tok_out)| {
                    let cb = tok * d2;
                    let c_row = &cv[cb..cb + d2];
                    let s_row = &sv[cb..cb + d2];
                    let k_tok_in = &kv[tok * n_kv_heads * d..(tok + 1) * n_kv_heads * d];
                    for h in 0..n_kv_heads {
                        let ki = &k_tok_in[h * d..(h + 1) * d];
                        let ko = &mut k_tok_out[h * d..(h + 1) * d];
                        if interleaved_pairs {
                            for j in 0..d2 {
                                let (a, b, c, s) = (ki[2 * j], ki[2 * j + 1], c_row[j], s_row[j]);
                                ko[2 * j] = a * c - b * s;
                                ko[2 * j + 1] = a * s + b * c;
                            }
                        } else {
                            for j in 0..d2 {
                                let (a, b, c, s) = (ki[j], ki[j + d2], c_row[j], s_row[j]);
                                ko[j] = a * c - b * s;
                                ko[j + d2] = a * s + b * c;
                            }
                        }
                    }
                });

            let qo_t = Tensor::from_vec(q_out, (total_tokens, n_q_heads, d), &Device::Cpu)?;
            let ko_t = Tensor::from_vec(k_out, (total_tokens, n_kv_heads, d), &Device::Cpu)?;
            Ok(Some((qo_t, ko_t)))
        }
        #[cfg(feature = "metal")]
        Device::Metal(dev) => {
            use crate::metal_backend::DslBinding;
            let (qs, ql) = qc.storage_and_layout();
            let (ks, kl) = kc.storage_and_layout();
            let (cs, cl) = cc.storage_and_layout();
            let (ss, sl) = sc.storage_and_layout();
            let (Storage::Metal(qm), Storage::Metal(km), Storage::Metal(cm), Storage::Metal(sm)) =
                (&*qs, &*ks, &*cs, &*ss)
            else {
                return Ok(None);
            };
            let q_el = total_tokens * n_q_heads * d;
            let k_el = total_tokens * n_kv_heads * d;
            let q_out_buf = dev
                .new_buffer_builder()
                .with_size_for(q_el, DType::F32)
                .with_label("vision_mrope_q_out")
                .build()?;
            let k_out_buf = dev
                .new_buffer_builder()
                .with_size_for(k_el, DType::F32)
                .with_label("vision_mrope_k_out")
                .build()?;
            let meta = [
                total_tokens as u32,
                n_q_heads as u32,
                n_kv_heads as u32,
                d as u32,
                interleaved_pairs as u32,
            ];
            let meta_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(meta.as_ptr().cast::<u8>(), std::mem::size_of_val(&meta))
            };
            let static_meta = [0u32; 14];
            let rows = total_tokens * (n_q_heads + n_kv_heads);
            let block = 128usize;
            let grid = objc2_metal::MTLSize {
                width: rows.div_ceil(block).max(1),
                height: 1,
                depth: 1,
            };
            let tg = objc2_metal::MTLSize {
                width: block,
                height: 1,
                depth: 1,
            };
            let b_sz = DType::F32.size_in_bytes();
            dev.dispatch_dsl_bindings(
                "vision_mrope_qk_f32",
                &[
                    DslBinding::In(qm.buffer(), ql.start_offset() * b_sz),
                    DslBinding::In(km.buffer(), kl.start_offset() * b_sz),
                    DslBinding::In(cm.buffer(), cl.start_offset() * b_sz),
                    DslBinding::In(sm.buffer(), sl.start_offset() * b_sz),
                    DslBinding::Out(&q_out_buf, 0),
                    DslBinding::Out(&k_out_buf, 0),
                    DslBinding::Bytes(meta_bytes),
                ],
                &static_meta,
                grid,
                tg,
            )?;
            let qo = crate::tensor::from_storage(
                Storage::Metal(crate::MetalStorage::new(q_out_buf, dev.clone(), q_el, DType::F32)),
                Shape::from((total_tokens, n_q_heads, d)),
                BackpropOp::none(),
                false,
            );
            let ko = crate::tensor::from_storage(
                Storage::Metal(crate::MetalStorage::new(k_out_buf, dev.clone(), k_el, DType::F32)),
                Shape::from((total_tokens, n_kv_heads, d)),
                BackpropOp::none(),
                false,
            );
            Ok(Some((qo, ko)))
        }
        #[cfg(feature = "wgpu")]
        Device::Wgpu(_) => {
            let (qs, ql) = qc.storage_and_layout();
            let (ks, kl) = kc.storage_and_layout();
            let (cs, cl) = cc.storage_and_layout();
            let (ss, sl) = sc.storage_and_layout();
            let (Storage::Wgpu(qw), Storage::Wgpu(kw), Storage::Wgpu(cw), Storage::Wgpu(sw)) =
                (&*qs, &*ks, &*cs, &*ss)
            else {
                return Ok(None);
            };
            let (qo_s, ko_s) = qw.vision_mrope_qk(ql, kw, kl, cw, cl, sw, sl, interleaved_pairs)?;
            let qo = crate::tensor::from_storage(
                Storage::Wgpu(qo_s),
                Shape::from((total_tokens, n_q_heads, d)),
                BackpropOp::none(),
                false,
            );
            let ko = crate::tensor::from_storage(
                Storage::Wgpu(ko_s),
                Shape::from((total_tokens, n_kv_heads, d)),
                BackpropOp::none(),
                false,
            );
            Ok(Some((qo, ko)))
        }
        _ => Ok(None),
    }
}

/// Fused `m x m` Spatial `PatchMerger` + LayerNorm (pre-shuffle or post-shuffle).
///
/// `x`: `[t * h * w, d]`, output: `[t * (h/m) * (w/m), m * m * d]`.
#[allow(clippy::too_many_arguments)]
pub fn try_vision_patch_merge_norm(
    x: &Tensor,
    gamma: &Tensor,
    beta: &Tensor,
    h: usize,
    w: usize,
    merge_size: usize,
    raster_input: bool,
    postshuffle_norm: bool,
    eps: f32,
) -> Result<Option<Tensor>> {
    if crate::autograd_live::blocked(&[x, gamma, beta]) {
        return Ok(None);
    }
    if x.dtype() != DType::F32 || gamma.dtype() != DType::F32 || beta.dtype() != DType::F32 {
        return Ok(None);
    }
    let (total_tokens, d) = x.dims2()?;
    let unit = merge_size * merge_size;
    if merge_size == 0 || h % merge_size != 0 || w % merge_size != 0 || total_tokens % unit != 0 {
        return Ok(None);
    }
    let frame_tokens = h * w;
    if frame_tokens == 0 || total_tokens % frame_tokens != 0 {
        return Ok(None);
    }
    let num_merged = total_tokens / unit;
    let merged_d = unit * d;
    let expected_norm_d = if postshuffle_norm { merged_d } else { d };
    if gamma.elem_count() != expected_norm_d || beta.elem_count() != expected_norm_d {
        return Ok(None);
    }

    let xc = ensure_contig(x)?;
    let gc = ensure_contig(gamma)?;
    let bc = ensure_contig(beta)?;

    match xc.device() {
        Device::Cpu => {
            let (xs, xl) = xc.storage_and_layout();
            let (gs, gl) = gc.storage_and_layout();
            let (bs, bl) = bc.storage_and_layout();
            let (Storage::Cpu(CpuStorage::F32(xv)), Storage::Cpu(CpuStorage::F32(gv)), Storage::Cpu(CpuStorage::F32(bv))) =
                (&*xs, &*gs, &*bs)
            else {
                return Ok(None);
            };
            let xv = &xv[xl.start_offset()..xl.start_offset() + total_tokens * d];
            let gv = &gv[gl.start_offset()..gl.start_offset() + expected_norm_d];
            let bv = &bv[bl.start_offset()..bl.start_offset() + expected_norm_d];
            let mh = h / merge_size;
            let mw = w / merge_size;
            let per_frame = mh * mw;
            let mut out = vec![0.0f32; num_merged * merged_d];

            out.par_chunks_mut(merged_d)
                .enumerate()
                .for_each(|(out_row, dst)| {
                    let ti = out_row / per_frame;
                    let rem = out_row - ti * per_frame;
                    let br = rem / mw;
                    let bc_i = rem - br * mw;
                    if postshuffle_norm {
                        let mut sum = 0.0f32;
                        for sub in 0..unit {
                            let in_tok = if raster_input {
                                (ti * h + br * merge_size + sub / merge_size) * w
                                    + (bc_i * merge_size + sub % merge_size)
                            } else {
                                out_row * unit + sub
                            };
                            let src = &xv[in_tok * d..(in_tok + 1) * d];
                            let dslice = &mut dst[sub * d..(sub + 1) * d];
                            dslice.copy_from_slice(src);
                            for &v in src {
                                sum += v;
                            }
                        }
                        let mean = sum / merged_d as f32;
                        let mut var_s = 0.0f32;
                        for &v in dst.iter() {
                            let diff = v - mean;
                            var_s += diff * diff;
                        }
                        let inv_std = 1.0f32 / (var_s / merged_d as f32 + eps).sqrt();
                        for k in 0..merged_d {
                            dst[k] = (dst[k] - mean) * inv_std * gv[k] + bv[k];
                        }
                    } else {
                        for sub in 0..unit {
                            let in_tok = if raster_input {
                                (ti * h + br * merge_size + sub / merge_size) * w
                                    + (bc_i * merge_size + sub % merge_size)
                            } else {
                                out_row * unit + sub
                            };
                            let src = &xv[in_tok * d..(in_tok + 1) * d];
                            let mut sum = 0.0f32;
                            for &v in src {
                                sum += v;
                            }
                            let mean = sum / d as f32;
                            let mut var_s = 0.0f32;
                            for &v in src {
                                let diff = v - mean;
                                var_s += diff * diff;
                            }
                            let inv_std = 1.0f32 / (var_s / d as f32 + eps).sqrt();
                            let dslice = &mut dst[sub * d..(sub + 1) * d];
                            for c in 0..d {
                                dslice[c] = (src[c] - mean) * inv_std * gv[c] + bv[c];
                            }
                        }
                    }
                });
            Ok(Some(Tensor::from_vec(out, (num_merged, merged_d), &Device::Cpu)?))
        }
        #[cfg(feature = "metal")]
        Device::Metal(dev) => {
            use crate::metal_backend::DslBinding;
            let (xs, xl) = xc.storage_and_layout();
            let (gs, gl) = gc.storage_and_layout();
            let (bs, bl) = bc.storage_and_layout();
            let (Storage::Metal(xm), Storage::Metal(gm), Storage::Metal(bm)) = (&*xs, &*gs, &*bs)
            else {
                return Ok(None);
            };
            let out_el = num_merged * merged_d;
            let out_buf = dev
                .new_buffer_builder()
                .with_size_for(out_el, DType::F32)
                .with_label("vision_patch_merge_norm_out")
                .build()?;
            let eps_arr = [eps];
            let eps_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(eps_arr.as_ptr().cast::<u8>(), std::mem::size_of_val(&eps_arr))
            };
            let meta = [
                num_merged as u32,
                h as u32,
                w as u32,
                d as u32,
                merge_size as u32,
                raster_input as u32,
                postshuffle_norm as u32,
            ];
            let meta_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(meta.as_ptr().cast::<u8>(), std::mem::size_of_val(&meta))
            };
            let static_meta = [0u32; 12];
            let b_sz = DType::F32.size_in_bytes();
            dev.dispatch_dsl_bindings(
                "vision_patch_merge_norm_blk_f32",
                &[
                    DslBinding::In(xm.buffer(), xl.start_offset() * b_sz),
                    DslBinding::In(gm.buffer(), gl.start_offset() * b_sz),
                    DslBinding::In(bm.buffer(), bl.start_offset() * b_sz),
                    DslBinding::Out(&out_buf, 0),
                    DslBinding::Bytes(eps_bytes),
                    DslBinding::Bytes(meta_bytes),
                ],
                &static_meta,
                objc2_metal::MTLSize {
                    width: num_merged,
                    height: 1,
                    depth: 1,
                },
                objc2_metal::MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            )?;
            Ok(Some(crate::tensor::from_storage(
                Storage::Metal(crate::MetalStorage::new(out_buf, dev.clone(), out_el, DType::F32)),
                Shape::from((num_merged, merged_d)),
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "wgpu")]
        Device::Wgpu(_) => {
            let (xs, xl) = xc.storage_and_layout();
            let (gs, gl) = gc.storage_and_layout();
            let (bs, bl) = bc.storage_and_layout();
            let (Storage::Wgpu(xw), Storage::Wgpu(gw), Storage::Wgpu(bw)) = (&*xs, &*gs, &*bs)
            else {
                return Ok(None);
            };
            let out_s = xw.vision_patch_merge_norm(
                xl,
                gw,
                gl,
                bw,
                bl,
                num_merged,
                h,
                w,
                d,
                merge_size,
                raster_input,
                postshuffle_norm,
                eps,
            )?;
            Ok(Some(crate::tensor::from_storage(
                Storage::Wgpu(out_s),
                Shape::from((num_merged, merged_d)),
                BackpropOp::none(),
                false,
            )))
        }
        _ => Ok(None),
    }
}

/// Variable-resolution packed `cu_seqlens` Vision SDPA in a single dispatch.
///
/// `q: [total_tokens, n_heads, d]`, `k`/`v: [total_tokens, n_kv_heads, d]`,
/// `cu_seqlens: &[u32]` (`[num_seqs + 1]`).
pub fn try_vision_varlen_sdpa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    cu_seqlens: &[u32],
    scale: f32,
    causal: bool,
) -> Result<Option<Tensor>> {
    if crate::autograd_live::blocked(&[q, k, v]) {
        return Ok(None);
    }
    if q.dtype() != DType::F32 || k.dtype() != DType::F32 || v.dtype() != DType::F32 {
        return Ok(None);
    }
    let (total_tokens, n_heads, d) = q.dims3()?;
    let (kt, n_kv_heads, kd) = k.dims3()?;
    let (vt, nv_heads, vd) = v.dims3()?;
    if kt != total_tokens
        || vt != total_tokens
        || kd != d
        || vd != d
        || n_kv_heads == 0
        || n_kv_heads != nv_heads
        || n_heads % n_kv_heads != 0
        || cu_seqlens.len() < 2
        || *cu_seqlens.last().unwrap_or(&0) as usize != total_tokens
    {
        return Ok(None);
    }
    if total_tokens == 0 {
        return Ok(Some(q.clone()));
    }

    let qc = ensure_contig(q)?;
    let kc = ensure_contig(k)?;
    let vc = ensure_contig(v)?;

    match qc.device() {
        Device::Cpu => {
            let (qs, ql) = qc.storage_and_layout();
            let (ks, kl) = kc.storage_and_layout();
            let (vs, vl) = vc.storage_and_layout();
            let (Storage::Cpu(CpuStorage::F32(qv)), Storage::Cpu(CpuStorage::F32(kv)), Storage::Cpu(CpuStorage::F32(vv))) =
                (&*qs, &*ks, &*vs)
            else {
                return Ok(None);
            };
            let qv = &qv[ql.start_offset()..ql.start_offset() + total_tokens * n_heads * d];
            let kv = &kv[kl.start_offset()..kl.start_offset() + total_tokens * n_kv_heads * d];
            let vv = &vv[vl.start_offset()..vl.start_offset() + total_tokens * n_kv_heads * d];
            let groups = n_heads / n_kv_heads;
            let num_seqs = cu_seqlens.len() - 1;
            let mut seg_of_tok = vec![(0usize, 0usize); total_tokens];
            for s in 0..num_seqs {
                let st = cu_seqlens[s] as usize;
                let en = cu_seqlens[s + 1] as usize;
                for slot in &mut seg_of_tok[st..en] {
                    *slot = (st, en);
                }
            }

            let mut out = vec![0.0f32; total_tokens * n_heads * d];
            out.par_chunks_mut(d).enumerate().for_each_init(
                || vec![0.0f32; d],
                |acc, (row, out_row)| {
                    let tok = row / n_heads;
                    let h = row - tok * n_heads;
                    let kv_h = h / groups;
                    let (seg_start, mut seg_end) = seg_of_tok[tok];
                    if causal && tok + 1 < seg_end {
                        seg_end = tok + 1;
                    }
                    let q_row = &qv[row * d..(row + 1) * d];
                    acc.fill(0.0);
                    let mut m = f32::NEG_INFINITY;
                    let mut l = 0.0f32;
                    for kk in seg_start..seg_end {
                        let kbase = (kk * n_kv_heads + kv_h) * d;
                        let k_row = &kv[kbase..kbase + d];
                        let v_row = &vv[kbase..kbase + d];
                        let mut score = 0.0f32;
                        for dd in 0..d {
                            score += q_row[dd] * k_row[dd];
                        }
                        score *= scale;
                        let new_m = m.max(score);
                        let corr = (m - new_m).exp();
                        let p = (score - new_m).exp();
                        l = l * corr + p;
                        for dd in 0..d {
                            acc[dd] = acc[dd] * corr + p * v_row[dd];
                        }
                        m = new_m;
                    }
                    let inv = if l > 0.0 { 1.0 / l } else { 0.0 };
                    for dd in 0..d {
                        out_row[dd] = acc[dd] * inv;
                    }
                },
            );
            Ok(Some(Tensor::from_vec(out, (total_tokens, n_heads, d), &Device::Cpu)?))
        }
        #[cfg(feature = "metal")]
        Device::Metal(dev) => {
            if d > 128 {
                return Ok(None);
            }
            use crate::metal_backend::DslBinding;
            let (qs, ql) = qc.storage_and_layout();
            let (ks, kl) = kc.storage_and_layout();
            let (vs, vl) = vc.storage_and_layout();
            let (Storage::Metal(qm), Storage::Metal(km), Storage::Metal(vm)) = (&*qs, &*ks, &*vs)
            else {
                return Ok(None);
            };
            let out_el = total_tokens * n_heads * d;
            let out_buf = dev
                .new_buffer_builder()
                .with_size_for(out_el, DType::F32)
                .with_label("vision_varlen_sdpa_out")
                .build()?;
            let cu_buf = dev.new_buffer_with_data(cu_seqlens)?;
            let scale_arr = [scale];
            let scale_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(
                    scale_arr.as_ptr().cast::<u8>(),
                    std::mem::size_of_val(&scale_arr),
                )
            };
            let num_seqs = cu_seqlens.len() - 1;
            let meta = [
                total_tokens as u32,
                n_heads as u32,
                n_kv_heads as u32,
                d as u32,
                num_seqs as u32,
                causal as u32,
            ];
            let meta_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(meta.as_ptr().cast::<u8>(), std::mem::size_of_val(&meta))
            };
            let static_meta = [0u32; 14];
            let b_sz = DType::F32.size_in_bytes();
            dev.dispatch_dsl_bindings(
                "vision_varlen_sdpa_blk_f32",
                &[
                    DslBinding::In(qm.buffer(), ql.start_offset() * b_sz),
                    DslBinding::In(km.buffer(), kl.start_offset() * b_sz),
                    DslBinding::In(vm.buffer(), vl.start_offset() * b_sz),
                    DslBinding::In(&cu_buf, 0),
                    DslBinding::Out(&out_buf, 0),
                    DslBinding::Bytes(scale_bytes),
                    DslBinding::Bytes(meta_bytes),
                ],
                &static_meta,
                objc2_metal::MTLSize {
                    width: total_tokens * n_heads,
                    height: 1,
                    depth: 1,
                },
                objc2_metal::MTLSize {
                    width: 128,
                    height: 1,
                    depth: 1,
                },
            )?;
            Ok(Some(crate::tensor::from_storage(
                Storage::Metal(crate::MetalStorage::new(out_buf, dev.clone(), out_el, DType::F32)),
                Shape::from((total_tokens, n_heads, d)),
                BackpropOp::none(),
                false,
            )))
        }
        #[cfg(feature = "wgpu")]
        Device::Wgpu(_) => {
            if d > 256 {
                return Ok(None);
            }
            let (qs, ql) = qc.storage_and_layout();
            let (ks, kl) = kc.storage_and_layout();
            let (vs, vl) = vc.storage_and_layout();
            let (Storage::Wgpu(qw), Storage::Wgpu(kw), Storage::Wgpu(vw)) = (&*qs, &*ks, &*vs)
            else {
                return Ok(None);
            };
            let out_s = qw.vision_varlen_sdpa(ql, kw, kl, vw, vl, cu_seqlens, scale, causal)?;
            Ok(Some(crate::tensor::from_storage(
                Storage::Wgpu(out_s),
                Shape::from((total_tokens, n_heads, d)),
                BackpropOp::none(),
                false,
            )))
        }
        _ => Ok(None),
    }
}
