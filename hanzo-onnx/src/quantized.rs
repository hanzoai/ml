use std::collections::HashMap;

use hanzo_ml::{bail, DType, Device, Result, Tensor};
use rayon::prelude::*;

use crate::eval::{get_attr, get_attr_opt, normalize_axes, read_i64_vec};
use crate::onnx;
use crate::value::Value;

pub const ONNX_DTYPE_UINT8: i32 = 2;
pub const ONNX_DTYPE_INT8: i32 = 3;
pub const ONNX_DTYPE_UINT4: i32 = 21;
pub const ONNX_DTYPE_INT4: i32 = 22;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OnnxQuantDType {
    Uint8,
    Int8,
    Uint4,
    Int4,
}

impl OnnxQuantDType {
    pub fn from_proto_data_type(dt: i32) -> Option<Self> {
        match dt {
            ONNX_DTYPE_UINT8 => Some(Self::Uint8),
            ONNX_DTYPE_INT8 => Some(Self::Int8),
            ONNX_DTYPE_UINT4 => Some(Self::Uint4),
            ONNX_DTYPE_INT4 => Some(Self::Int4),
            _ => None,
        }
    }

    pub const fn bits(self) -> usize {
        match self {
            Self::Uint8 | Self::Int8 => 8,
            Self::Uint4 | Self::Int4 => 4,
        }
    }

    pub const fn is_signed(self) -> bool {
        match self {
            Self::Int8 | Self::Int4 => true,
            Self::Uint8 | Self::Uint4 => false,
        }
    }

    #[inline]
    pub fn decode_at(self, bytes: &[u8], elem_idx: usize) -> Result<i32> {
        match self {
            Self::Uint8 => bytes.get(elem_idx).map(|&b| b as i32).ok_or_else(|| {
                hanzo_ml::Error::Msg(format!("uint8 offset {elem_idx} out of bounds"))
            }),
            Self::Int8 => bytes
                .get(elem_idx)
                .map(|&b| (b as i8) as i32)
                .ok_or_else(|| {
                    hanzo_ml::Error::Msg(format!("int8 offset {elem_idx} out of bounds"))
                }),
            Self::Uint4 | Self::Int4 => {
                let byte_idx = elem_idx / 2;
                let b = *bytes.get(byte_idx).ok_or_else(|| {
                    hanzo_ml::Error::Msg(format!("4-bit byte offset {byte_idx} out of bounds"))
                })?;
                let nib = if elem_idx.is_multiple_of(2) {
                    b & 0x0f
                } else {
                    (b >> 4) & 0x0f
                };
                if self.is_signed() && (nib & 0x08) != 0 {
                    Ok((nib as i32) - 16)
                } else {
                    Ok(nib as i32)
                }
            }
        }
    }
}

/// Preserved sub-byte / signed-8-bit ONNX tensor payload for `TensorProto` initializers and
/// `Constant` nodes (`INT8`, `UINT4`, `INT4`), whose ONNX element types have no direct 1:1 `DType`
/// in `hanzo-ml`.
#[derive(Debug, Clone)]
pub struct RawQuantTensor {
    pub qtype: OnnxQuantDType,
    pub dims: Vec<usize>,
    pub bytes: Vec<u8>,
}

impl RawQuantTensor {
    /// Intercepts `INT8` (3), `UINT4` (21), and `INT4` (22) `TensorProto` payloads.
    pub fn from_proto(t: &onnx::TensorProto) -> Result<Option<Self>> {
        let Some(qtype) = OnnxQuantDType::from_proto_data_type(t.data_type) else {
            return Ok(None);
        };
        // Leave `Uint8` initializers on the standard `get_tensor` path unless sub-byte/signed.
        if qtype == OnnxQuantDType::Uint8 {
            return Ok(None);
        }
        let mut dims = Vec::with_capacity(t.dims.len());
        for &d in &t.dims {
            if d < 0 {
                bail!("negative dim {d} in quantized TensorProto {}", t.name);
            }
            dims.push(d as usize);
        }
        let numel: usize = dims.iter().product();
        let bytes = if !t.raw_data.is_empty() {
            t.raw_data.clone()
        } else if !t.int32_data.is_empty() {
            match qtype {
                OnnxQuantDType::Int8 => t.int32_data.iter().map(|&v| (v as i8) as u8).collect(),
                OnnxQuantDType::Uint4 | OnnxQuantDType::Int4 => {
                    let mut out = vec![0u8; t.int32_data.len().div_ceil(2)];
                    for (i, &v) in t.int32_data.iter().enumerate() {
                        let nib = (v as u8) & 0x0f;
                        if i.is_multiple_of(2) {
                            out[i / 2] |= nib;
                        } else {
                            out[i / 2] |= nib << 4;
                        }
                    }
                    out
                }
                OnnxQuantDType::Uint8 => unreachable!(),
            }
        } else if numel == 0 {
            Vec::new()
        } else {
            bail!(
                "quantized TensorProto {} ({qtype:?}) has neither raw_data nor int32_data",
                t.name
            )
        };
        Ok(Some(Self { qtype, dims, bytes }))
    }

    /// Build a compatible `Tensor` placeholder for `Edges` so topological/shape queries and `Cast`
    /// still see valid storage without failing `Tensor::from_raw_buffer`.
    pub fn placeholder_tensor(&self) -> Result<Tensor> {
        match self.qtype {
            OnnxQuantDType::Int8 => {
                let vals: Vec<i16> = self.bytes.iter().map(|&b| (b as i8) as i16).collect();
                Tensor::from_vec(vals, self.dims.as_slice(), &Device::Cpu)
            }
            OnnxQuantDType::Uint8 => {
                Tensor::from_vec(self.bytes.clone(), self.dims.as_slice(), &Device::Cpu)
            }
            OnnxQuantDType::Uint4 | OnnxQuantDType::Int4 => {
                Tensor::from_vec(self.bytes.clone(), self.bytes.len(), &Device::Cpu)
            }
        }
    }

    /// Convert to an `f32` `Tensor` with logical shape `self.dims`.
    pub fn to_f32_tensor(&self, device: &Device) -> Result<Tensor> {
        let numel: usize = self.dims.iter().product();
        let mut out = Vec::with_capacity(numel);
        for i in 0..numel {
            out.push(self.qtype.decode_at(&self.bytes, i)? as f32);
        }
        Tensor::from_vec(out, self.dims.as_slice(), device)
    }
}

fn row_major_strides(dims: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; dims.len()];
    for i in (0..dims.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * dims[i + 1];
    }
    strides
}

fn tensor_to_f32_vec(t: &Tensor) -> Result<Vec<f32>> {
    t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()
}

enum QuantSource {
    /// Raw sub-byte/8-bit storage packed linearly across logical elements (`UINT4`/`INT4`/`INT8`/`UINT8`).
    LinearBytes {
        qtype: OnnxQuantDType,
        dims: Vec<usize>,
        bytes: Vec<u8>,
    },
    /// `U8` tensor packing two 4-bit nibbles per byte along `quantize_axis`.
    AxisPackedU4 {
        logical_dims: Vec<usize>,
        packed_dims: Vec<usize>,
        quantize_axis: usize,
        bytes: Vec<u8>,
    },
    /// Arbitrary integer or float tensor already unpacked into `f32` element-for-element.
    UnpackedF32 { dims: Vec<usize>, data: Vec<f32> },
}

impl QuantSource {
    fn logical_dims(&self) -> &[usize] {
        match self {
            Self::LinearBytes { dims, .. } => dims,
            Self::AxisPackedU4 { logical_dims, .. } => logical_dims,
            Self::UnpackedF32 { dims, .. } => dims,
        }
    }

    fn read_at(
        &self,
        coord: &[usize],
        linear_strides: &[usize],
        packed_strides: &[usize],
    ) -> Result<f32> {
        match self {
            Self::LinearBytes { qtype, bytes, .. } => {
                let idx: usize = coord.iter().zip(linear_strides).map(|(&c, &s)| c * s).sum();
                Ok(qtype.decode_at(bytes, idx)? as f32)
            }
            Self::AxisPackedU4 {
                quantize_axis,
                bytes,
                ..
            } => {
                let q = coord[*quantize_axis];
                let byte_idx: usize = coord
                    .iter()
                    .enumerate()
                    .zip(packed_strides)
                    .map(|((a, &c), &s)| {
                        if a == *quantize_axis {
                            (c / 2) * s
                        } else {
                            c * s
                        }
                    })
                    .sum();
                let b = *bytes.get(byte_idx).ok_or_else(|| {
                    hanzo_ml::Error::Msg(format!(
                        "GatherBlockQuantized packed byte index {byte_idx} out of bounds"
                    ))
                })?;
                let nib = if q.is_multiple_of(2) {
                    b & 0x0f
                } else {
                    (b >> 4) & 0x0f
                };
                Ok(nib as f32)
            }
            Self::UnpackedF32 { data, .. } => {
                let idx: usize = coord.iter().zip(linear_strides).map(|(&c, &s)| c * s).sum();
                Ok(data[idx])
            }
        }
    }
}

fn resolve_data_source(
    name: &str,
    values: &HashMap<String, Value>,
    quant_tensors: &HashMap<String, RawQuantTensor>,
    quantize_axis: usize,
    bits: usize,
    block_size: usize,
    n_blocks: usize,
) -> Result<QuantSource> {
    if let Some(qt) = quant_tensors.get(name) {
        return Ok(QuantSource::LinearBytes {
            qtype: qt.qtype,
            dims: qt.dims.clone(),
            bytes: qt.bytes.clone(),
        });
    }
    let tensor = values
        .get(name)
        .ok_or_else(|| hanzo_ml::Error::Msg(format!("cannot find input {name}")))?
        .tensor()?;
    let dims = tensor.dims().to_vec();
    match tensor.dtype() {
        DType::U8 => {
            let bytes = tensor.flatten_all()?.to_vec1::<u8>()?;
            if bits == 4 && quantize_axis < dims.len() {
                let dq = dims[quantize_axis];
                // Detect packed uint8 [.., ceil(orig_q / 2), ..] vs unpacked uint8 [.., orig_q, ..].
                let min_logical = n_blocks.saturating_sub(1) * block_size;
                let max_logical = n_blocks * block_size;
                let packed_double = dq * 2;
                if packed_double > min_logical && packed_double <= max_logical {
                    let mut logical_dims = dims.clone();
                    logical_dims[quantize_axis] = packed_double;
                    return Ok(QuantSource::AxisPackedU4 {
                        logical_dims,
                        packed_dims: dims,
                        quantize_axis,
                        bytes,
                    });
                }
            }
            Ok(QuantSource::LinearBytes {
                qtype: OnnxQuantDType::Uint8,
                dims,
                bytes,
            })
        }
        DType::I16 | DType::I32 | DType::I64 | DType::U32 => {
            let data = tensor_to_f32_vec(tensor)?;
            Ok(QuantSource::UnpackedF32 { dims, data })
        }
        other => bail!("unsupported quantized data dtype {other:?} for {name}"),
    }
}

fn resolve_zero_points_source(
    name: &str,
    values: &HashMap<String, Value>,
    quant_tensors: &HashMap<String, RawQuantTensor>,
    scale_dims: &[usize],
    quantize_axis: usize,
    bits: usize,
) -> Result<QuantSource> {
    if let Some(qt) = quant_tensors.get(name) {
        return Ok(QuantSource::LinearBytes {
            qtype: qt.qtype,
            dims: qt.dims.clone(),
            bytes: qt.bytes.clone(),
        });
    }
    let tensor = values
        .get(name)
        .ok_or_else(|| hanzo_ml::Error::Msg(format!("cannot find zero_points {name}")))?
        .tensor()?;
    let dims = tensor.dims().to_vec();
    if tensor.dtype() == DType::U8
        && bits == 4
        && quantize_axis < dims.len()
        && quantize_axis < scale_dims.len()
    {
        let zp_q = dims[quantize_axis];
        let s_q = scale_dims[quantize_axis];
        if s_q > 0
            && zp_q == s_q.div_ceil(2)
            && (zp_q < s_q || s_q == 1 && tensor.elem_count() * 2 >= scale_dims.iter().product())
        {
            // Packed 4-bit zero_points in U8 when ceil(n_blocks/2) < n_blocks (or packed scalar/1-block).
            let packed_bytes = tensor.flatten_all()?.to_vec1::<u8>()?;
            if zp_q < s_q {
                return Ok(QuantSource::AxisPackedU4 {
                    logical_dims: scale_dims.to_vec(),
                    packed_dims: dims,
                    quantize_axis,
                    bytes: packed_bytes,
                });
            }
        }
    }
    Ok(QuantSource::UnpackedF32 {
        dims,
        data: tensor_to_f32_vec(tensor)?,
    })
}

/// Evaluate `ai.onnx::DequantizeLinear` (scalar, per-axis, or opset-21 blocked).
pub fn eval_dequantize_linear(
    node: &onnx::NodeProto,
    values: &HashMap<String, Value>,
    quant_tensors: &HashMap<String, RawQuantTensor>,
) -> Result<Tensor> {
    let x_name = &node.input[0];
    let scale_tensor = values
        .get(&node.input[1])
        .ok_or_else(|| hanzo_ml::Error::Msg(format!("missing x_scale for {}", node.name)))?
        .tensor()?;
    let out_dtype = scale_tensor.dtype();
    let scales = tensor_to_f32_vec(scale_tensor)?;
    let scale_dims = scale_tensor.dims();

    let (x_dims, x_vals): (Vec<usize>, Vec<f32>) = if let Some(qt) = quant_tensors.get(x_name) {
        let n: usize = qt.dims.iter().product();
        let mut vals = Vec::with_capacity(n);
        for i in 0..n {
            vals.push(qt.qtype.decode_at(&qt.bytes, i)? as f32);
        }
        (qt.dims.clone(), vals)
    } else {
        let xt = values
            .get(x_name)
            .ok_or_else(|| hanzo_ml::Error::Msg(format!("missing x for {}", node.name)))?
            .tensor()?;
        (xt.dims().to_vec(), tensor_to_f32_vec(xt)?)
    };

    let zp_vals: Option<(Vec<usize>, Vec<f32>)> =
        if let Some(zp_name) = node.input.get(2).filter(|s| !s.is_empty()) {
            if let Some(qt) = quant_tensors.get(zp_name) {
                let n: usize = qt.dims.iter().product();
                let mut vals = Vec::with_capacity(n);
                for i in 0..n {
                    vals.push(qt.qtype.decode_at(&qt.bytes, i)? as f32);
                }
                Some((qt.dims.clone(), vals))
            } else {
                let zt = values
                    .get(zp_name)
                    .ok_or_else(|| hanzo_ml::Error::Msg(format!("missing x_zero_point {zp_name}")))?
                    .tensor()?;
                Some((zt.dims().to_vec(), tensor_to_f32_vec(zt)?))
            }
        } else {
            None
        };

    let block_size = get_attr_opt::<i64>(node, "block_size")?
        .copied()
        .unwrap_or(0) as usize;
    let rank = x_dims.len();
    let raw_axis = get_attr_opt::<i64>(node, "axis")?.copied().unwrap_or(1);
    let axis = if rank == 0 {
        0
    } else {
        let norm = if raw_axis < 0 {
            rank as i64 + raw_axis
        } else {
            raw_axis
        };
        if norm < 0 || norm >= rank as i64 {
            bail!("DequantizeLinear axis {raw_axis} out of bounds for rank {rank}");
        }
        norm as usize
    };

    let n = x_vals.len();
    let mut out = Vec::with_capacity(n);
    if scale_dims.is_empty() || scales.len() == 1 {
        let s = scales[0];
        let zp = zp_vals
            .as_ref()
            .and_then(|(_, v)| v.first().copied())
            .unwrap_or(0.0);
        for v in x_vals {
            out.push((v - zp) * s);
        }
    } else if scale_dims.len() == 1 && block_size == 0 {
        let x_strides = row_major_strides(&x_dims);
        let axis_dim = x_dims[axis];
        if scales.len() != axis_dim {
            bail!(
                "DequantizeLinear per-axis scale len {} != axis dim {axis_dim}",
                scales.len()
            );
        }
        let axis_stride = x_strides[axis];
        for (idx, v) in x_vals.into_iter().enumerate() {
            let a_idx = (idx / axis_stride) % axis_dim;
            let s = scales[a_idx];
            let zp = zp_vals.as_ref().map(|(_, z)| z[a_idx]).unwrap_or(0.0);
            out.push((v - zp) * s);
        }
    } else {
        // Blocked / same-rank N-D quantization (ONNX opset 21).
        let eff_block = if block_size > 0 { block_size } else { 1 };
        let x_strides = row_major_strides(&x_dims);
        let s_strides = row_major_strides(scale_dims);
        let zp_strides = zp_vals.as_ref().map(|(d, _)| row_major_strides(d));
        let mut coord = vec![0usize; rank];
        for (idx, v) in x_vals.into_iter().enumerate() {
            let mut rem = idx;
            for d in 0..rank {
                coord[d] = rem / x_strides[d];
                rem %= x_strides[d];
            }
            let s_idx: usize = coord
                .iter()
                .enumerate()
                .map(|(d, &c)| {
                    let bc = if d == axis && block_size > 0 {
                        c / eff_block
                    } else {
                        c
                    };
                    let capped = if scale_dims[d] == 1 { 0 } else { bc };
                    capped * s_strides[d]
                })
                .sum();
            let zp = if let (Some((zd, zv)), Some(zs)) = (&zp_vals, &zp_strides) {
                if zv.len() == 1 {
                    zv[0]
                } else {
                    let zi: usize = coord
                        .iter()
                        .enumerate()
                        .map(|(d, &c)| {
                            let bc = if d == axis && block_size > 0 {
                                c / eff_block
                            } else {
                                c
                            };
                            let capped = if zd[d] == 1 { 0 } else { bc };
                            capped * zs[d]
                        })
                        .sum();
                    zv[zi]
                }
            } else {
                0.0
            };
            out.push((v - zp) * scales[s_idx]);
        }
    }
    Tensor::from_vec(out, x_dims.as_slice(), scale_tensor.device())?.to_dtype(out_dtype)
}

/// Evaluate `com.microsoft::GatherBlockQuantized` (4-bit/8-bit block-quantized embedding gather).
pub fn eval_gather_block_quantized(
    node: &onnx::NodeProto,
    values: &HashMap<String, Value>,
    quant_tensors: &HashMap<String, RawQuantTensor>,
) -> Result<Tensor> {
    if node.input.len() < 3 {
        bail!("GatherBlockQuantized requires at least 3 inputs (data, indices, scales)");
    }
    let bits = get_attr_opt::<i64>(node, "bits")?.copied().unwrap_or(4) as usize;
    if bits != 4 && bits != 8 {
        bail!("GatherBlockQuantized unsupported bits={bits} (expected 4 or 8)");
    }
    let block_size = get_attr_opt::<i64>(node, "block_size")?
        .copied()
        .unwrap_or(128) as usize;
    if block_size == 0 {
        bail!("GatherBlockQuantized block_size must be >= 1");
    }

    let indices_t = values
        .get(&node.input[1])
        .ok_or_else(|| hanzo_ml::Error::Msg(format!("missing indices for {}", node.name)))?
        .tensor()?;
    let scales_t = values
        .get(&node.input[2])
        .ok_or_else(|| hanzo_ml::Error::Msg(format!("missing scales for {}", node.name)))?
        .tensor()?;
    let out_dtype = scales_t.dtype();
    let scale_dims = scales_t.dims().to_vec();
    let scales_f32 = tensor_to_f32_vec(scales_t)?;

    // Determine data rank via scales rank (data & scales always share rank).
    let rank = scale_dims.len();
    if rank == 0 {
        bail!("GatherBlockQuantized scales must have rank >= 1");
    }
    let raw_g_axis = get_attr_opt::<i64>(node, "gather_axis")?
        .copied()
        .unwrap_or(0);
    let raw_q_axis = get_attr_opt::<i64>(node, "quantize_axis")?
        .copied()
        .unwrap_or(1);
    let axes = normalize_axes(&[raw_g_axis, raw_q_axis], rank)?;
    let gather_axis = axes[0];
    let quantize_axis = axes[1];
    if gather_axis == quantize_axis {
        bail!("GatherBlockQuantized gather_axis ({gather_axis}) must differ from quantize_axis");
    }

    let n_blocks = scale_dims[quantize_axis];
    let data_src = resolve_data_source(
        &node.input[0],
        values,
        quant_tensors,
        quantize_axis,
        bits,
        block_size,
        n_blocks,
    )?;
    let logical_dims = data_src.logical_dims().to_vec();
    if logical_dims.len() != rank {
        bail!(
            "GatherBlockQuantized data rank {} != scales rank {rank}",
            logical_dims.len()
        );
    }

    let zp_src = if let Some(zp_name) = node.input.get(3).filter(|s| !s.is_empty()) {
        Some(resolve_zero_points_source(
            zp_name,
            values,
            quant_tensors,
            &scale_dims,
            quantize_axis,
            bits,
        )?)
    } else {
        None
    };

    let dim_gather = logical_dims[gather_axis] as i64;
    let raw_indices = read_i64_vec(&indices_t.flatten_all()?)?;
    let mut norm_indices = Vec::with_capacity(raw_indices.len());
    for &idx in &raw_indices {
        let pos = if idx < 0 { dim_gather + idx } else { idx };
        if pos < 0 || pos >= dim_gather {
            bail!(
                "GatherBlockQuantized index {idx} out of bounds for axis {gather_axis} dim {dim_gather}"
            );
        }
        norm_indices.push(pos as usize);
    }

    let mut out_dims = Vec::with_capacity(rank - 1 + indices_t.rank());
    out_dims.extend_from_slice(&logical_dims[..gather_axis]);
    out_dims.extend_from_slice(indices_t.dims());
    out_dims.extend_from_slice(&logical_dims[gather_axis + 1..]);

    let linear_strides = row_major_strides(&logical_dims);
    let packed_strides = match &data_src {
        QuantSource::AxisPackedU4 { packed_dims, .. } => row_major_strides(packed_dims),
        _ => Vec::new(),
    };
    let scale_strides = row_major_strides(&scale_dims);
    let zp_linear_strides = zp_src
        .as_ref()
        .map(|z| row_major_strides(z.logical_dims()))
        .unwrap_or_default();
    let zp_packed_strides = match &zp_src {
        Some(QuantSource::AxisPackedU4 { packed_dims, .. }) => row_major_strides(packed_dims),
        _ => Vec::new(),
    };

    let left_dims = &logical_dims[..gather_axis];
    let right_dims = &logical_dims[gather_axis + 1..];
    let left_count: usize = left_dims.iter().product();
    let right_count: usize = right_dims.iter().product();
    let left_strides = row_major_strides(left_dims);
    let right_strides = row_major_strides(right_dims);

    let out_len: usize = out_dims.iter().product();
    let mut out = Vec::with_capacity(out_len);
    let mut coord = vec![0usize; rank];
    let mut block_coord = vec![0usize; rank];
    let mut zp_coord = vec![0usize; rank];

    for l in 0..left_count {
        let mut rem_l = l;
        for d in 0..gather_axis {
            coord[d] = rem_l / left_strides[d];
            rem_l %= left_strides[d];
        }
        for &g_idx in &norm_indices {
            coord[gather_axis] = g_idx;
            for r in 0..right_count {
                let mut rem_r = r;
                for (c, &rs) in coord[(gather_axis + 1)..rank]
                    .iter_mut()
                    .zip(right_strides.iter())
                {
                    *c = rem_r / rs;
                    rem_r %= rs;
                }
                let q_val = data_src.read_at(&coord, &linear_strides, &packed_strides)?;

                block_coord.copy_from_slice(&coord);
                block_coord[quantize_axis] = coord[quantize_axis] / block_size;
                let s_idx: usize = block_coord
                    .iter()
                    .enumerate()
                    .map(|(d, &c)| {
                        let c = if scale_dims[d] == 1 { 0 } else { c };
                        c * scale_strides[d]
                    })
                    .sum();
                let zp_val = if let Some(zp) = &zp_src {
                    let zd = zp.logical_dims();
                    zp_coord.copy_from_slice(&block_coord);
                    for (d, c) in zp_coord.iter_mut().enumerate() {
                        if zd.get(d).copied().unwrap_or(1) == 1 {
                            *c = 0;
                        }
                    }
                    zp.read_at(&zp_coord, &zp_linear_strides, &zp_packed_strides)?
                } else {
                    0.0
                };
                out.push((q_val - zp_val) * scales_f32[s_idx]);
            }
        }
    }

    Tensor::from_vec(out, out_dims.as_slice(), scales_t.device())?.to_dtype(out_dtype)
}

#[inline]
fn unpack_nbits(bytes: &[u8], bit_idx: usize, bits: usize) -> f32 {
    let total_bit = bit_idx * bits;
    let byte_idx = total_bit / 8;
    let shift = total_bit % 8;
    let mask = (1u32 << bits) - 1;
    let val = if shift + bits <= 8 {
        ((bytes[byte_idx] as u32) >> shift) & mask
    } else {
        let lo = (bytes[byte_idx] as u32) >> shift;
        let hi = (bytes.get(byte_idx + 1).copied().unwrap_or(0) as u32) << (8 - shift);
        (lo | hi) & mask
    };
    val as f32
}

/// Evaluate `com.microsoft::MatMulNBits`: `A @ dequant(B) (+ bias)`.
pub fn eval_matmul_nbits(
    node: &onnx::NodeProto,
    values: &HashMap<String, Value>,
    quant_tensors: &HashMap<String, RawQuantTensor>,
) -> Result<Tensor> {
    if node.input.len() < 3 {
        bail!("MatMulNBits requires A, B, and scales inputs");
    }
    let a = values
        .get(&node.input[0])
        .ok_or_else(|| hanzo_ml::Error::Msg(format!("missing A for {}", node.name)))?
        .tensor()?;
    let k = *get_attr::<i64>(node, "K")? as usize;
    let n = *get_attr::<i64>(node, "N")? as usize;
    let bits = get_attr_opt::<i64>(node, "bits")?.copied().unwrap_or(4) as usize;
    let block_size = get_attr_opt::<i64>(node, "block_size")?
        .copied()
        .unwrap_or(32) as usize;
    if !matches!(bits, 2 | 4 | 8) || block_size == 0 || k == 0 || n == 0 {
        bail!("MatMulNBits invalid parameters K={k} N={n} bits={bits} block_size={block_size}");
    }

    let b_bytes = if let Some(qt) = quant_tensors.get(&node.input[1]) {
        qt.bytes.clone()
    } else {
        let bt = values
            .get(&node.input[1])
            .ok_or_else(|| hanzo_ml::Error::Msg(format!("missing B for {}", node.name)))?
            .tensor()?;
        bt.flatten_all()?.to_vec1::<u8>()?
    };
    let scales_t = values
        .get(&node.input[2])
        .ok_or_else(|| hanzo_ml::Error::Msg(format!("missing scales for {}", node.name)))?
        .tensor()?;
    let scales = tensor_to_f32_vec(scales_t)?;

    let k_blocks = k.div_ceil(block_size);
    let blob_bytes = (block_size * bits).div_ceil(8);
    let expected_b = n * k_blocks * blob_bytes;
    if b_bytes.len() < expected_b {
        bail!(
            "MatMulNBits B byte len {} < expected {expected_b} (N={n}, k_blocks={k_blocks}, blob={blob_bytes})",
            b_bytes.len()
        );
    }
    if scales.len() < n * k_blocks {
        bail!(
            "MatMulNBits scales len {} < expected {}",
            scales.len(),
            n * k_blocks
        );
    }

    enum ZpData {
        Default(f32),
        Unpacked(Vec<f32>),
        Packed { bytes: Vec<u8>, row_bytes: usize },
    }
    let zp = if let Some(zp_name) = node.input.get(3).filter(|s| !s.is_empty()) {
        if let Some(qt) = quant_tensors.get(zp_name) {
            let mut vals = Vec::with_capacity(n * k_blocks);
            for i in 0..(n * k_blocks) {
                vals.push(qt.qtype.decode_at(&qt.bytes, i)? as f32);
            }
            ZpData::Unpacked(vals)
        } else {
            let zt = values
                .get(zp_name)
                .ok_or_else(|| hanzo_ml::Error::Msg(format!("missing zero_points {zp_name}")))?
                .tensor()?;
            let packed_row_bytes = (k_blocks * bits).div_ceil(8);
            if zt.dtype() == DType::U8
                && bits < 8
                && zt.elem_count() == n * packed_row_bytes
                && packed_row_bytes < k_blocks
            {
                ZpData::Packed {
                    bytes: zt.flatten_all()?.to_vec1::<u8>()?,
                    row_bytes: packed_row_bytes,
                }
            } else {
                ZpData::Unpacked(tensor_to_f32_vec(zt)?)
            }
        }
    } else {
        ZpData::Default((1u32 << (bits - 1)) as f32)
    };

    let g_idx: Option<Vec<usize>> =
        if let Some(g_name) = node.input.get(4).filter(|s| !s.is_empty()) {
            let gt = values
                .get(g_name)
                .ok_or_else(|| hanzo_ml::Error::Msg(format!("missing g_idx {g_name}")))?
                .tensor()?;
            let gv = read_i64_vec(&gt.flatten_all()?)?;
            Some(gv.into_iter().map(|v| v.max(0) as usize).collect())
        } else {
            None
        };

    // Dequantize + multiply. For decode / small-M without `g_idx`, avoid materializing an [N, K]
    // f32 matrix by accumulating dot products directly per output column in parallel.
    let out_dtype = a.dtype();
    let a_dims = a.dims();
    if a_dims.is_empty() || *a_dims.last().unwrap() != k {
        bail!("MatMulNBits input A shape {a_dims:?} incompatible with K={k}");
    }
    let m = a.elem_count() / k;

    #[inline]
    fn read_zp_block(zp: &ZpData, ni: usize, grp: usize, k_blocks: usize, bits: usize) -> f32 {
        match zp {
            ZpData::Default(d) => *d,
            ZpData::Unpacked(v) => v[ni * k_blocks + grp],
            ZpData::Packed { bytes, row_bytes } => {
                unpack_nbits(&bytes[ni * *row_bytes..(ni + 1) * *row_bytes], grp, bits)
            }
        }
    }

    let mut out = if m <= 8 && g_idx.is_none() {
        let a_f32 = a.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let compute_col = |ni: usize| -> Vec<f32> {
            let mut col_accs = vec![0.0f32; m];
            for seq_blk in 0..k_blocks {
                let k_start = seq_blk * block_size;
                let k_len = (k - k_start).min(block_size);
                let scale = scales[ni * k_blocks + seq_blk];
                let zp_val = read_zp_block(&zp, ni, seq_blk, k_blocks, bits);
                let blob_off = (ni * k_blocks + seq_blk) * blob_bytes;
                let blob = &b_bytes[blob_off..blob_off + blob_bytes];
                if bits == 4 {
                    let pairs = k_len / 2;
                    for (p, &byte) in blob.iter().enumerate().take(pairs) {
                        let w0 = ((byte & 0x0f) as f32 - zp_val) * scale;
                        let w1 = (((byte >> 4) & 0x0f) as f32 - zp_val) * scale;
                        let kk = k_start + p * 2;
                        for mi in 0..m {
                            let row = &a_f32[mi * k..mi * k + k];
                            col_accs[mi] += row[kk] * w0 + row[kk + 1] * w1;
                        }
                    }
                    if k_len % 2 == 1 {
                        let byte = blob[pairs];
                        let w0 = ((byte & 0x0f) as f32 - zp_val) * scale;
                        let kk = k_start + pairs * 2;
                        for mi in 0..m {
                            col_accs[mi] += a_f32[mi * k + kk] * w0;
                        }
                    }
                } else if bits == 8 {
                    for (j, &byte) in blob.iter().take(k_len).enumerate() {
                        let w = (byte as f32 - zp_val) * scale;
                        let kk = k_start + j;
                        for mi in 0..m {
                            col_accs[mi] += a_f32[mi * k + kk] * w;
                        }
                    }
                } else {
                    for j in 0..k_len {
                        let q = unpack_nbits(blob, j, bits);
                        let w = (q - zp_val) * scale;
                        let kk = k_start + j;
                        for mi in 0..m {
                            col_accs[mi] += a_f32[mi * k + kk] * w;
                        }
                    }
                }
            }
            col_accs
        };

        let cols: Vec<Vec<f32>> = if n * k >= 16384 {
            (0..n).into_par_iter().map(compute_col).collect()
        } else {
            (0..n).map(compute_col).collect()
        };
        let mut out_vec = vec![0.0f32; m * n];
        for (ni, col) in cols.into_iter().enumerate() {
            for mi in 0..m {
                out_vec[mi * n + ni] = col[mi];
            }
        }
        let mut out_shape = a_dims[..a_dims.len() - 1].to_vec();
        out_shape.push(n);
        Tensor::from_vec(out_vec, out_shape.as_slice(), a.device())?
    } else {
        let dequant_row = |ni: usize| -> Vec<f32> {
            let mut row = Vec::with_capacity(k);
            for seq_blk in 0..k_blocks {
                let k_start = seq_blk * block_size;
                let k_len = (k - k_start).min(block_size);
                let blob_off = (ni * k_blocks + seq_blk) * blob_bytes;
                let blob = &b_bytes[blob_off..blob_off + blob_bytes];
                if let Some(gi) = g_idx.as_ref() {
                    for j in 0..k_len {
                        let ki = k_start + j;
                        let q = unpack_nbits(blob, j, bits);
                        let grp = gi[ki];
                        let scale = scales[ni * k_blocks + grp];
                        let zp_val = read_zp_block(&zp, ni, grp, k_blocks, bits);
                        row.push((q - zp_val) * scale);
                    }
                } else {
                    let scale = scales[ni * k_blocks + seq_blk];
                    let zp_val = read_zp_block(&zp, ni, seq_blk, k_blocks, bits);
                    if bits == 4 {
                        let pairs = k_len / 2;
                        for &byte in blob.iter().take(pairs) {
                            row.push(((byte & 0x0f) as f32 - zp_val) * scale);
                            row.push((((byte >> 4) & 0x0f) as f32 - zp_val) * scale);
                        }
                        if k_len % 2 == 1 {
                            row.push(((blob[pairs] & 0x0f) as f32 - zp_val) * scale);
                        }
                    } else if bits == 8 {
                        for &byte in blob.iter().take(k_len) {
                            row.push((byte as f32 - zp_val) * scale);
                        }
                    } else {
                        for j in 0..k_len {
                            let q = unpack_nbits(blob, j, bits);
                            row.push((q - zp_val) * scale);
                        }
                    }
                }
            }
            row
        };
        let rows: Vec<Vec<f32>> = if n * k >= 16384 {
            (0..n).into_par_iter().map(dequant_row).collect()
        } else {
            (0..n).map(dequant_row).collect()
        };
        let mut w_nk = Vec::with_capacity(n * k);
        for r in rows {
            w_nk.extend_from_slice(&r);
        }
        let w_t = Tensor::from_vec(w_nk, (n, k), a.device())?.t()?;
        a.to_dtype(DType::F32)?.broadcast_matmul(&w_t)?
    };
    if let Some(bias_name) = node.input.get(5).filter(|s| !s.is_empty()) {
        let bias = values
            .get(bias_name)
            .ok_or_else(|| hanzo_ml::Error::Msg(format!("missing bias {bias_name}")))?
            .tensor()?
            .to_dtype(DType::F32)?;
        out = out.broadcast_add(&bias)?;
    }
    out.to_dtype(out_dtype)
}

/// Evaluate `com.microsoft::MultiHeadAttention`.
pub fn eval_multi_head_attention(
    node: &onnx::NodeProto,
    values: &HashMap<String, Value>,
) -> Result<Vec<Value>> {
    let q_in = values
        .get(&node.input[0])
        .ok_or_else(|| hanzo_ml::Error::Msg(format!("missing query for {}", node.name)))?
        .tensor()?;
    let num_heads = *get_attr::<i64>(node, "num_heads")? as usize;
    if num_heads == 0 {
        bail!("MultiHeadAttention num_heads must be > 0");
    }
    let unidirectional = get_attr_opt::<i64>(node, "unidirectional")?
        .copied()
        .unwrap_or(0)
        != 0;
    let scale_opt = get_attr_opt::<f32>(node, "scale")?.copied();

    let orig_dt = q_in.dtype();
    let get_opt_t = |idx: usize| -> Result<Option<&Tensor>> {
        match node.input.get(idx).filter(|s| !s.is_empty()) {
            None => Ok(None),
            Some(name) => Ok(Some(
                values
                    .get(name)
                    .ok_or_else(|| {
                        hanzo_ml::Error::Msg(format!("missing input {name} for {}", node.name))
                    })?
                    .tensor()?,
            )),
        }
    };

    let k_in = get_opt_t(1)?;
    let v_in = get_opt_t(2)?;
    let bias_in = get_opt_t(3)?;
    let key_pad_mask = get_opt_t(4)?;
    let attn_mask = get_opt_t(5)?;
    let past_k = get_opt_t(6)?;
    let past_v = get_opt_t(7)?;

    let (mut q, mut k, mut v, b_sz, sq, q_hidden) = match (q_in.dims(), k_in, v_in) {
        ([b, s, h3], None, None) => {
            // Packed QKV: [B, S, 3 * H]
            let hidden = h3 / 3;
            let chunks = q_in.to_dtype(DType::F32)?.chunk(3, 2)?;
            (
                chunks[0].clone(),
                chunks[1].clone(),
                chunks[2].clone(),
                *b,
                *s,
                hidden,
            )
        }
        ([b, s, h], Some(kt), Some(vt)) if kt.rank() == 3 && vt.rank() == 3 => (
            q_in.to_dtype(DType::F32)?,
            kt.to_dtype(DType::F32)?,
            vt.to_dtype(DType::F32)?,
            *b,
            *s,
            *h,
        ),
        ([b, nh, s, hd], Some(kt), Some(vt)) if kt.rank() == 4 && vt.rank() == 4 => {
            // 4D [B, num_heads, S, head_dim]
            if *nh != num_heads {
                bail!("MultiHeadAttention 4D num_heads mismatch {nh} vs {num_heads}");
            }
            let q4 = q_in.to_dtype(DType::F32)?;
            let k4 = kt.to_dtype(DType::F32)?;
            let v4 = vt.to_dtype(DType::F32)?;
            let hidden = nh * hd;
            let q3 = q4.transpose(1, 2)?.reshape((*b, *s, hidden))?;
            let ks = kt.dim(2)?;
            let khid = kt.dim(1)? * kt.dim(3)?;
            let k3 = k4.transpose(1, 2)?.reshape((*b, ks, khid))?;
            let vs = vt.dim(2)?;
            let vhid = vt.dim(1)? * vt.dim(3)?;
            let v3 = v4.transpose(1, 2)?.reshape((*b, vs, vhid))?;
            (q3, k3, v3, *b, *s, hidden)
        }
        ([b, s, h], Some(kt), None) if kt.rank() == 4 => {
            // Packed KV in k_in: [B, S_k, num_heads, 2, head_dim] or similar
            bail!(
                "MultiHeadAttention unsupported packed KV shape {:?} with missing V in {}",
                kt.dims(),
                node.name
            );
        }
        other => bail!("MultiHeadAttention unsupported input shapes {other:?}"),
    };

    if let Some(bias) = bias_in {
        let bf = bias.to_dtype(DType::F32)?.flatten_all()?;
        let kh = k.dim(2)?;
        let vh = v.dim(2)?;
        if bf.elem_count() == q_hidden + kh + vh {
            q = q.broadcast_add(&bf.narrow(0, 0, q_hidden)?)?;
            k = k.broadcast_add(&bf.narrow(0, q_hidden, kh)?)?;
            v = v.broadcast_add(&bf.narrow(0, q_hidden + kh, vh)?)?;
        } else if bf.elem_count() == q_hidden {
            q = q.broadcast_add(&bf)?;
        } else {
            bail!(
                "MultiHeadAttention bias len {} incompatible with Q({q_hidden})/K({kh})/V({vh})",
                bf.elem_count()
            );
        }
    }

    let head_dim = q_hidden / num_heads;
    let v_hidden = v.dim(2)?;
    let v_head_dim = v_hidden / num_heads;
    let sk = k.dim(1)?;

    let q4 = q
        .reshape((b_sz, sq, num_heads, head_dim))?
        .transpose(1, 2)?
        .contiguous()?;
    let mut k4 = k
        .reshape((b_sz, sk, num_heads, head_dim))?
        .transpose(1, 2)?
        .contiguous()?;
    let mut v4 = v
        .reshape((b_sz, sk, num_heads, v_head_dim))?
        .transpose(1, 2)?
        .contiguous()?;

    if let (Some(pk), Some(pv)) = (past_k, past_v) {
        k4 = Tensor::cat(&[&pk.to_dtype(DType::F32)?, &k4], 2)?;
        v4 = Tensor::cat(&[&pv.to_dtype(DType::F32)?, &v4], 2)?;
    }

    let total_sk = k4.dim(2)?;
    let scale = scale_opt.unwrap_or_else(|| 1.0 / (head_dim as f32).sqrt()) as f64;
    let mut scores = (q4.matmul(&k4.transpose(2, 3)?.contiguous()?)? * scale)?;

    if unidirectional && sq > 1 {
        let mut mask = vec![0.0f32; sq * total_sk];
        let offset = total_sk.saturating_sub(sq);
        for qi in 0..sq {
            for ki in (qi + offset + 1)..total_sk {
                mask[qi * total_sk + ki] = f32::NEG_INFINITY;
            }
        }
        let cm = Tensor::from_vec(mask, (1, 1, sq, total_sk), q_in.device())?;
        scores = scores.broadcast_add(&cm)?;
    }

    if let Some(kpm) = key_pad_mask {
        let m_f = if kpm.dtype() == DType::U8 {
            let zero = kpm.zeros_like()?;
            let is_zero = kpm.eq(&zero)?.to_dtype(DType::F32)?;
            (is_zero * -1e9)?
        } else {
            let kv_f = kpm.to_dtype(DType::F32)?;
            let zero = kv_f.zeros_like()?;
            let is_zero = kv_f.eq(&zero)?.to_dtype(DType::F32)?;
            (is_zero * -1e9)?
        };
        let reshaped = match kpm.rank() {
            2 => m_f.reshape((kpm.dim(0)?, 1, 1, kpm.dim(1)?))?,
            _ => m_f,
        };
        scores = scores.broadcast_add(&reshaped)?;
    }

    if let Some(am) = attn_mask {
        let mask_t = match am.dims() {
            [b, s_q, s_k] if *b == b_sz => am.unsqueeze(1)?,
            [b, nh, s_q, s_k] if *b == b_sz && (*nh == 1 || *nh == num_heads) => am.clone(),
            [s_q, s_k] => am.reshape((1, 1, *s_q, *s_k))?,
            [s_k] => am.reshape((1, 1, 1, *s_k))?,
            _ => am.clone(),
        };
        let additive = if mask_t.dtype() == DType::U8 {
            let zero = mask_t.zeros_like()?;
            let masked = mask_t.eq(&zero)?.to_dtype(DType::F32)?;
            (masked * -1e9)?
        } else {
            mask_t.to_dtype(DType::F32)?
        };
        scores = scores.broadcast_add(&additive)?;
    }

    let probs = hanzo_nn::ops::softmax_last_dim(&scores)?;
    let ctx = probs.matmul(&v4)?;
    let out = ctx
        .transpose(1, 2)?
        .contiguous()?
        .reshape((b_sz, sq, v_hidden))?
        .to_dtype(orig_dt)?;

    let mut outs = vec![Value::Tensor(out)];
    if node.output.get(1).is_some_and(|s| !s.is_empty()) {
        outs.push(Value::Tensor(k4.to_dtype(orig_dt)?));
    }
    if node.output.get(2).is_some_and(|s| !s.is_empty()) {
        outs.push(Value::Tensor(v4.to_dtype(orig_dt)?));
    }
    Ok(outs)
}

/// Dispatch operators in the `com.microsoft` domain.
pub fn eval_microsoft(
    node: &onnx::NodeProto,
    values: &HashMap<String, Value>,
    quant_tensors: &HashMap<String, RawQuantTensor>,
) -> Result<Vec<Value>> {
    match node.op_type.as_str() {
        "GatherBlockQuantized" => Ok(vec![Value::Tensor(eval_gather_block_quantized(
            node,
            values,
            quant_tensors,
        )?)]),
        "MatMulNBits" => Ok(vec![Value::Tensor(eval_matmul_nbits(
            node,
            values,
            quant_tensors,
        )?)]),
        "DequantizeLinear" => Ok(vec![Value::Tensor(eval_dequantize_linear(
            node,
            values,
            quant_tensors,
        )?)]),
        "MultiHeadAttention" => eval_multi_head_attention(node, values),
        other => bail!(
            "unsupported com.microsoft op_type {other} for op {}",
            node.name
        ),
    }
}
