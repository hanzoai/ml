//! Zero-mmap safetensors host streaming via positional `read_at` (`pread`).
//!
//! Avoids `memmap2` / `safe_open` `rw-p` VMAs and unified-memory copy-on-write
//! `Private_Dirty` page leaks by reading only the requested expert byte slice
//! into a reusable CPU staging buffer and decoding into an owned, non-aliased
//! [`Tensor`].

use hanzo_ml::{DType, Device, Result, Tensor};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

/// Upper bound on safetensors JSON header length to reject malformed inputs fail-closed.
const MAX_HEADER_BYTES: usize = 128 * 1024 * 1024;

/// Supported floating-point safetensors dtypes for expert streaming.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SafetensorsDtype {
    Bf16,
    F16,
    F32,
}

impl SafetensorsDtype {
    pub fn from_header_str(name: &str) -> Result<Self> {
        match name {
            "BF16" => Ok(Self::Bf16),
            "F16" => Ok(Self::F16),
            "F32" => Ok(Self::F32),
            other => hanzo_ml::bail!("unsupported safetensors dtype {other:?} (expected BF16, F16, or F32)"),
        }
    }

    pub fn from_hanzo_dtype(dtype: DType) -> Result<Self> {
        match dtype {
            DType::BF16 => Ok(Self::Bf16),
            DType::F16 => Ok(Self::F16),
            DType::F32 => Ok(Self::F32),
            other => hanzo_ml::bail!("unsupported tensor dtype {other:?} (expected BF16, F16, or F32)"),
        }
    }

    pub fn as_header_str(self) -> &'static str {
        match self {
            Self::Bf16 => "BF16",
            Self::F16 => "F16",
            Self::F32 => "F32",
        }
    }

    pub fn to_hanzo_dtype(self) -> DType {
        match self {
            Self::Bf16 => DType::BF16,
            Self::F16 => DType::F16,
            Self::F32 => DType::F32,
        }
    }

    pub fn elem_bytes(self) -> usize {
        match self {
            Self::Bf16 | Self::F16 => 2,
            Self::F32 => 4,
        }
    }
}

/// Parsed safetensors tensor descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetensorsTensorInfo {
    pub dtype: SafetensorsDtype,
    pub shape: Vec<usize>,
    pub data_start: u64,
    pub data_end: u64,
}

/// Parsed safetensors header without mapping the file.
#[derive(Debug, Clone)]
pub struct SafetensorsHeader {
    pub base_offset: u64,
    pub metadata: BTreeMap<String, String>,
    pub tensors: HashMap<String, SafetensorsTensorInfo>,
}

/// Positional exact read (`pread` loop) returning an explicit error on short read / EOF.
#[cfg(unix)]
pub fn read_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> Result<()> {
    use std::os::unix::fs::FileExt;
    while !buf.is_empty() {
        match file.read_at(buf, offset) {
            Ok(0) => hanzo_ml::bail!(
                "short read (EOF) at offset {offset} with {} bytes remaining",
                buf.len()
            ),
            Ok(n) => {
                buf = &mut buf[n..];
                offset = offset.checked_add(n as u64).ok_or_else(|| {
                    hanzo_ml::Error::Msg(format!("file offset overflow after reading {n} bytes"))
                })?;
            }
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(err.into()),
        }
    }
    Ok(())
}

#[cfg(not(unix))]
pub fn read_exact_at(_file: &File, _buf: &mut [u8], _offset: u64) -> Result<()> {
    hanzo_ml::bail!("zero-mmap positional reads require a unix platform")
}

/// Read and validate a safetensors header strictly via `read_exact_at`.
pub fn read_safetensors_header(file: &File) -> Result<SafetensorsHeader> {
    let file_len = file.metadata()?.len();
    let mut len_bytes = [0u8; 8];
    read_exact_at(file, &mut len_bytes, 0)?;
    let header_len_u64 = u64::from_le_bytes(len_bytes);
    if header_len_u64 == 0 || header_len_u64 > MAX_HEADER_BYTES as u64 {
        hanzo_ml::bail!(
            "invalid safetensors header length {header_len_u64} (max {MAX_HEADER_BYTES})"
        );
    }
    let header_len = header_len_u64 as usize;
    let base_offset = 8u64
        .checked_add(header_len_u64)
        .ok_or_else(|| hanzo_ml::Error::Msg("safetensors header offset overflow".to_string()))?;
    if base_offset > file_len {
        hanzo_ml::bail!(
            "safetensors header length {header_len_u64} exceeds file size {file_len}"
        );
    }

    let mut header_buf = vec![0u8; header_len];
    read_exact_at(file, &mut header_buf, 8)?;
    let root: Value = serde_json::from_slice(&header_buf).map_err(hanzo_ml::Error::wrap)?;
    let obj = root
        .as_object()
        .ok_or_else(|| hanzo_ml::Error::Msg("safetensors header is not a JSON object".to_string()))?;

    let mut metadata = BTreeMap::new();
    let mut tensors = HashMap::new();

    for (key, val) in obj {
        if key == "__metadata__" {
            if let Some(meta_obj) = val.as_object() {
                for (mk, mv) in meta_obj {
                    let s = mv.as_str().map(str::to_owned).unwrap_or_else(|| mv.to_string());
                    metadata.insert(mk.clone(), s);
                }
            }
            continue;
        }
        let info = val.as_object().ok_or_else(|| {
            hanzo_ml::Error::Msg(format!("safetensors entry {key:?} is not an object"))
        })?;
        let dtype_str = info
            .get("dtype")
            .and_then(Value::as_str)
            .ok_or_else(|| hanzo_ml::Error::Msg(format!("tensor {key:?} missing dtype")))?;
        let dtype = SafetensorsDtype::from_header_str(dtype_str)?;
        let shape_arr = info
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| hanzo_ml::Error::Msg(format!("tensor {key:?} missing shape")))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for dim in shape_arr {
            let d = dim.as_u64().ok_or_else(|| {
                hanzo_ml::Error::Msg(format!("tensor {key:?} has non-integer dimension {dim}"))
            })?;
            shape.push(d as usize);
        }
        let offs = info
            .get("data_offsets")
            .and_then(Value::as_array)
            .filter(|a| a.len() == 2)
            .ok_or_else(|| {
                hanzo_ml::Error::Msg(format!("tensor {key:?} missing 2-element data_offsets"))
            })?;
        let data_start = offs[0].as_u64().ok_or_else(|| {
            hanzo_ml::Error::Msg(format!("tensor {key:?} invalid data_offsets[0]"))
        })?;
        let data_end = offs[1].as_u64().ok_or_else(|| {
            hanzo_ml::Error::Msg(format!("tensor {key:?} invalid data_offsets[1]"))
        })?;
        if data_end < data_start {
            hanzo_ml::bail!(
                "tensor {key:?} has inverted data_offsets [{data_start}, {data_end}]"
            );
        }
        let abs_end = base_offset.checked_add(data_end).ok_or_else(|| {
            hanzo_ml::Error::Msg(format!("tensor {key:?} data_end overflow"))
        })?;
        if abs_end > file_len {
            hanzo_ml::bail!(
                "tensor {key:?} byte range [{data_start}, {data_end}] exceeds file size {file_len}"
            );
        }
        tensors.insert(
            key.clone(),
            SafetensorsTensorInfo {
                dtype,
                shape,
                data_start,
                data_end,
            },
        );
    }

    Ok(SafetensorsHeader {
        base_offset,
        metadata,
        tensors,
    })
}

/// Write F32 tensors + optional `__metadata__` to standard safetensors format without mmap.
pub fn write_safetensors_file(
    path: &Path,
    tensors: &BTreeMap<String, Tensor>,
    metadata: Option<&BTreeMap<String, String>>,
) -> Result<u64> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let mut header = Map::new();
    if let Some(meta) = metadata {
        let mut meta_map = Map::new();
        for (k, v) in meta {
            meta_map.insert(k.clone(), Value::String(v.clone()));
        }
        header.insert("__metadata__".to_string(), Value::Object(meta_map));
    }

    let mut payload_chunks: Vec<Vec<u8>> = Vec::with_capacity(tensors.len());
    let mut cursor = 0u64;

    for (name, tensor) in tensors {
        if tensor.dtype() != DType::F32 {
            hanzo_ml::bail!(
                "write_safetensors_file currently expects F32 tensors, got {:?} for {name:?}",
                tensor.dtype()
            );
        }
        let vals = tensor.detach().flatten_all()?.to_vec1::<f32>()?;
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let start = cursor;
        cursor = cursor
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| hanzo_ml::Error::Msg("safetensors payload size overflow".to_string()))?;
        let mut entry = Map::new();
        entry.insert("dtype".to_string(), Value::String("F32".to_string()));
        entry.insert(
            "shape".to_string(),
            Value::Array(tensor.dims().iter().map(|&d| Value::from(d as u64)).collect()),
        );
        entry.insert(
            "data_offsets".to_string(),
            Value::Array(vec![Value::from(start), Value::from(cursor)]),
        );
        header.insert(name.clone(), Value::Object(entry));
        payload_chunks.push(bytes);
    }

    let header_bytes = serde_json::to_vec(&Value::Object(header)).map_err(hanzo_ml::Error::wrap)?;
    let mut file = File::create(path)?;
    file.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
    file.write_all(&header_bytes)?;
    for chunk in &payload_chunks {
        file.write_all(chunk)?;
    }
    file.flush()?;
    Ok(8 + header_bytes.len() as u64 + cursor)
}

#[derive(Debug, Clone)]
struct ExpertMeta {
    shard_path: PathBuf,
    tensor_offset: u64,
    n_experts: usize,
    row_shape: Vec<usize>,
    dtype: SafetensorsDtype,
    row_bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct StagingKey {
    proj_name: String,
    row_shape: Vec<usize>,
    dtype: SafetensorsDtype,
}

/// Zero-mmap safetensors routed-expert streamer backed by `read_at` and reusable staging buffers.
pub struct SafetensorsExpertStream {
    locations: HashMap<(usize, String), (PathBuf, String)>,
    files: HashMap<PathBuf, File>,
    headers: HashMap<PathBuf, SafetensorsHeader>,
    meta: HashMap<(usize, String), ExpertMeta>,
    staging: HashMap<StagingKey, Vec<u8>>,
    staging_allocations: usize,
    reads_completed: u64,
    bytes_read: u64,
}

impl Default for SafetensorsExpertStream {
    fn default() -> Self {
        Self::new()
    }
}

impl SafetensorsExpertStream {
    pub fn new() -> Self {
        Self {
            locations: HashMap::new(),
            files: HashMap::new(),
            headers: HashMap::new(),
            meta: HashMap::new(),
            staging: HashMap::new(),
            staging_allocations: 0,
            reads_completed: 0,
            bytes_read: 0,
        }
    }

    pub fn register(
        &mut self,
        layer_idx: usize,
        proj_name: impl Into<String>,
        shard_path: PathBuf,
        tensor_key: impl Into<String>,
    ) {
        self.locations
            .insert((layer_idx, proj_name.into()), (shard_path, tensor_key.into()));
    }

    pub fn has_layer(&self, layer_idx: usize) -> bool {
        self.locations.contains_key(&(layer_idx, "gate_up_proj".to_string()))
            && self.locations.contains_key(&(layer_idx, "down_proj".to_string()))
    }

    pub fn assert_complete(&self, num_hidden_layers: usize) -> Result<()> {
        let missing: Vec<usize> = (0..num_hidden_layers)
            .filter(|&li| !self.has_layer(li))
            .collect();
        if !missing.is_empty() {
            hanzo_ml::bail!(
                "missing routed expert tensors for {}/{num_hidden_layers} layers: {:?}",
                missing.len(),
                &missing[..missing.len().min(8)]
            );
        }
        Ok(())
    }

    /// Number of CPU staging buffers allocated (stays bounded across arbitrary expert reads).
    pub fn staging_allocations(&self) -> usize {
        self.staging_allocations
    }

    pub fn reads_completed(&self) -> u64 {
        self.reads_completed
    }

    pub fn bytes_read(&self) -> u64 {
        self.bytes_read
    }

    fn resolve_meta(&mut self, layer_idx: usize, proj_name: &str) -> Result<ExpertMeta> {
        let loc_key = (layer_idx, proj_name.to_string());
        if let Some(m) = self.meta.get(&loc_key) {
            return Ok(m.clone());
        }
        let (shard_path, tensor_key) = self.locations.get(&loc_key).cloned().ok_or_else(|| {
            hanzo_ml::Error::Msg(format!(
                "routed expert tensor not registered: layer={layer_idx} proj={proj_name}"
            ))
        })?;
        if !self.files.contains_key(&shard_path) {
            let file = File::open(&shard_path)?;
            let header = read_safetensors_header(&file)?;
            self.files.insert(shard_path.clone(), file);
            self.headers.insert(shard_path.clone(), header);
        }
        let header = self
            .headers
            .get(&shard_path)
            .expect("header inserted with file");
        let info = header.tensors.get(&tensor_key).ok_or_else(|| {
            hanzo_ml::Error::Msg(format!(
                "tensor {tensor_key:?} not found in shard {}",
                shard_path.display()
            ))
        })?;
        if info.shape.len() < 2 {
            hanzo_ml::bail!(
                "expected >=2D routed expert tensor for {tensor_key:?}, got {:?}",
                info.shape
            );
        }
        let n_experts = info.shape[0];
        if n_experts == 0 {
            hanzo_ml::bail!("routed expert tensor {tensor_key:?} has zero experts");
        }
        let row_shape = info.shape[1..].to_vec();
        let row_elems = row_shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| hanzo_ml::Error::Msg(format!("shape overflow for {tensor_key:?}")))?;
        let row_bytes = row_elems
            .checked_mul(info.dtype.elem_bytes())
            .ok_or_else(|| hanzo_ml::Error::Msg(format!("byte size overflow for {tensor_key:?}")))?;
        let expected_total = (n_experts as u64)
            .checked_mul(row_bytes as u64)
            .ok_or_else(|| hanzo_ml::Error::Msg(format!("tensor size overflow for {tensor_key:?}")))?;
        let actual_total = info.data_end - info.data_start;
        if actual_total != expected_total {
            hanzo_ml::bail!(
                "byte size mismatch for {tensor_key:?}: header span {actual_total} != {expected_total}"
            );
        }
        let tensor_offset = header.base_offset.checked_add(info.data_start).ok_or_else(|| {
            hanzo_ml::Error::Msg(format!("tensor offset overflow for {tensor_key:?}"))
        })?;
        let meta = ExpertMeta {
            shard_path,
            tensor_offset,
            n_experts,
            row_shape,
            dtype: info.dtype,
            row_bytes,
        };
        self.meta.insert(loc_key, meta.clone());
        Ok(meta)
    }

    /// Read one expert slice via `read_at` into a reusable CPU staging buffer and return
    /// an owned, non-aliased [`Tensor`] (optionally enforcing `expected_dtype`).
    pub fn read_expert(
        &mut self,
        layer_idx: usize,
        proj_name: &str,
        expert_idx: usize,
        expected_dtype: Option<DType>,
        target_dtype: DType,
        device: &Device,
    ) -> Result<Tensor> {
        let meta = self.resolve_meta(layer_idx, proj_name)?;
        let actual_dtype = meta.dtype.to_hanzo_dtype();
        if let Some(exp) = expected_dtype {
            if actual_dtype != exp {
                hanzo_ml::bail!(
                    "expert dtype mismatch for layer={layer_idx} proj={proj_name}: expected {exp:?}, got {actual_dtype:?}"
                );
            }
        }
        if expert_idx >= meta.n_experts {
            hanzo_ml::bail!(
                "expert index {expert_idx} out of range [0, {}) for layer={layer_idx} proj={proj_name}",
                meta.n_experts
            );
        }
        let file = self
            .files
            .get(&meta.shard_path)
            .expect("shard file opened during resolve_meta");
        let stage_key = StagingKey {
            proj_name: proj_name.to_string(),
            row_shape: meta.row_shape.clone(),
            dtype: meta.dtype,
        };
        let buf = self.staging.entry(stage_key).or_insert_with(|| {
            self.staging_allocations += 1;
            vec![0u8; meta.row_bytes]
        });
        let offset = meta
            .tensor_offset
            .checked_add((expert_idx as u64) * (meta.row_bytes as u64))
            .ok_or_else(|| hanzo_ml::Error::Msg("expert read offset overflow".to_string()))?;
        read_exact_at(file, &mut buf[..meta.row_bytes], offset)?;
        self.reads_completed += 1;
        self.bytes_read += meta.row_bytes as u64;

        // `Tensor::from_raw_buffer` copies into a fresh owned buffer, guaranteeing non-aliasing
        // when `buf` is overwritten on the next `read_expert` call.
        let mut out = Tensor::from_raw_buffer(
            &buf[..meta.row_bytes],
            actual_dtype,
            &meta.row_shape,
            &Device::Cpu,
        )?;
        if target_dtype != actual_dtype {
            out = out.to_dtype(target_dtype)?;
        }
        if !device.same_device(&Device::Cpu) {
            out = out.to_device(device)?;
        }
        Ok(out)
    }

    /// Convenience helper reading `(gate_up_proj, down_proj)` for a routed MoE expert.
    pub fn get_moe_expert(
        &mut self,
        layer_idx: usize,
        expert_idx: usize,
        expected_dtype: Option<DType>,
        target_dtype: DType,
        device: &Device,
    ) -> Result<(Tensor, Tensor)> {
        let gate_up = self.read_expert(
            layer_idx,
            "gate_up_proj",
            expert_idx,
            expected_dtype,
            target_dtype,
            device,
        )?;
        let down = self.read_expert(
            layer_idx,
            "down_proj",
            expert_idx,
            expected_dtype,
            target_dtype,
            device,
        )?;
        Ok((gate_up, down))
    }

    /// Close all shard handles and release metadata + staging buffers.
    pub fn close(&mut self) {
        self.meta.clear();
        self.headers.clear();
        self.staging.clear();
        self.files.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::NamedTempFile;

    fn write_raw_safetensors(
        entries: &[(&str, &str, &[usize], Vec<u8>)],
    ) -> Result<NamedTempFile> {
        let mut tmp = NamedTempFile::new()?;
        let mut header = Map::new();
        let mut cursor = 0u64;
        for (name, dtype, shape, bytes) in entries {
            let start = cursor;
            cursor += bytes.len() as u64;
            let mut obj = Map::new();
            obj.insert("dtype".to_string(), Value::String((*dtype).to_string()));
            obj.insert(
                "shape".to_string(),
                Value::Array(shape.iter().map(|&d| Value::from(d as u64)).collect()),
            );
            obj.insert(
                "data_offsets".to_string(),
                Value::Array(vec![Value::from(start), Value::from(cursor)]),
            );
            header.insert((*name).to_string(), Value::Object(obj));
        }
        let header_bytes = serde_json::to_vec(&Value::Object(header)).map_err(hanzo_ml::Error::wrap)?;
        tmp.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
        tmp.write_all(&header_bytes)?;
        for (_, _, _, bytes) in entries {
            tmp.write_all(bytes)?;
        }
        tmp.flush()?;
        Ok(tmp)
    }

    #[test]
    fn read_at_streams_bf16_f16_f32_bit_exact_non_aliased_and_zero_mmap() -> Result<()> {
        let f32_vals: Vec<f32> = (0..12).map(|i| i as f32 * 0.5 - 1.5).collect();
        let f32_bytes: Vec<u8> = f32_vals.iter().flat_map(|v| v.to_le_bytes()).collect();

        // BF16 exact power-of-two/half bit patterns: 0.0, 0.5, 1.0, 2.0, -1.0, -2.0
        let bf16_bits: [u16; 6] = [0x0000, 0x3F00, 0x3F80, 0x4000, 0xBF80, 0xC000];
        let bf16_bytes: Vec<u8> = bf16_bits.iter().flat_map(|v| v.to_le_bytes()).collect();

        // F16 exact bit patterns: 0.0, 0.5, 1.0, 2.0, -1.0, -2.0
        let f16_bits: [u16; 6] = [0x0000, 0x3800, 0x3C00, 0x4000, 0xBC00, 0xC000];
        let f16_bytes: Vec<u8> = f16_bits.iter().flat_map(|v| v.to_le_bytes()).collect();

        let shard = write_raw_safetensors(&[
            ("l0.f32", "F32", &[3, 2, 2], f32_bytes),
            ("l0.bf16", "BF16", &[2, 3], bf16_bytes),
            ("l0.f16", "F16", &[2, 3], f16_bytes),
        ])?;
        let path = shard.path().to_path_buf();

        let mut stream = SafetensorsExpertStream::new();
        stream.register(0, "gate_up_proj", path.clone(), "l0.f32");
        stream.register(0, "bf16_proj", path.clone(), "l0.bf16");
        stream.register(0, "f16_proj", path.clone(), "l0.f16");

        let e0 = stream.read_expert(0, "gate_up_proj", 0, Some(DType::F32), DType::F32, &Device::Cpu)?;
        let e2 = stream.read_expert(0, "gate_up_proj", 2, Some(DType::F32), DType::F32, &Device::Cpu)?;
        // Non-aliasing: reading expert 2 must not overwrite expert 0.
        assert_eq!(e0.to_vec2::<f32>()?, vec![vec![-1.5, -1.0], vec![-0.5, 0.0]]);
        assert_eq!(e2.to_vec2::<f32>()?, vec![vec![2.5, 3.0], vec![3.5, 4.0]]);

        let b0 = stream.read_expert(0, "bf16_proj", 0, Some(DType::BF16), DType::F32, &Device::Cpu)?;
        let b1 = stream.read_expert(0, "bf16_proj", 1, Some(DType::BF16), DType::F32, &Device::Cpu)?;
        assert_eq!(b0.to_vec1::<f32>()?, vec![0.0, 0.5, 1.0]);
        assert_eq!(b1.to_vec1::<f32>()?, vec![2.0, -1.0, -2.0]);

        let h0 = stream.read_expert(0, "f16_proj", 0, Some(DType::F16), DType::F32, &Device::Cpu)?;
        let h1 = stream.read_expert(0, "f16_proj", 1, Some(DType::F16), DType::F32, &Device::Cpu)?;
        assert_eq!(h0.to_vec1::<f32>()?, vec![0.0, 0.5, 1.0]);
        assert_eq!(h1.to_vec1::<f32>()?, vec![2.0, -1.0, -2.0]);

        // Exactly 3 staging buffers allocated across 6 reads.
        assert_eq!(stream.staging_allocations(), 3);
        assert_eq!(stream.reads_completed(), 6);

        // Zero mmap VMAs pointing to the shard file.
        #[cfg(target_os = "linux")]
        {
            let maps = std::fs::read_to_string("/proc/self/maps")?;
            let needle = path.file_name().unwrap().to_string_lossy();
            assert!(
                !maps.lines().any(|line| line.contains(needle.as_ref())),
                "unexpected mmap VMA for streamed shard {needle}"
            );
        }

        // Explicit dtype mismatch error.
        let mismatch = stream.read_expert(0, "bf16_proj", 0, Some(DType::F32), DType::F32, &Device::Cpu);
        assert!(
            mismatch.unwrap_err().to_string().contains("dtype mismatch"),
            "expected dtype mismatch error"
        );

        // Explicit out-of-range error.
        assert!(stream
            .read_expert(0, "bf16_proj", 2, None, DType::F32, &Device::Cpu)
            .is_err());

        stream.close();
        Ok(())
    }

    #[test]
    fn short_read_returns_explicit_error() -> Result<()> {
        let mut tmp = NamedTempFile::new()?;
        tmp.write_all(&[1u8, 2, 3, 4])?;
        tmp.flush()?;
        let file = File::open(tmp.path())?;
        let mut buf = [0u8; 8];
        let err = read_exact_at(&file, &mut buf, 0).unwrap_err();
        assert!(err.to_string().contains("short read"), "unexpected error: {err}");
        Ok(())
    }
}
