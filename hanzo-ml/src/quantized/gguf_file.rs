//! Support for the [GGUF file format](https://github.com/philpax/ggml/blob/gguf-spec/docs/gguf.md).
//!
//! Spec: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md

use super::{GgmlDType, QTensor};
use crate::{Context, Device, Result};
use byteorder::{LittleEndian, ReadBytesExt, WriteBytesExt};
use std::collections::HashMap;
use std::sync::Arc;

pub const DEFAULT_ALIGNMENT: u64 = 32;

// Caps mirror ggml-org/llama.cpp#19856 (GGUF_MAX_STRING_LENGTH,
// GGUF_MAX_ARRAY_ELEMENTS) and GGML_MAX_DIMS from ggml.h. The depth cap
// bounds recursion through nested `Value::Array` so a crafted file cannot
// overflow the stack with a chain of arrays-of-arrays.
const GGUF_MAX_STRING_LENGTH: u64 = 1 << 30;
const GGUF_MAX_ARRAY_ELEMENTS: u64 = 1 << 30;
const GGUF_MAX_TENSOR_DIMS: u32 = 4;
const GGUF_MAX_VALUE_DEPTH: usize = 64;

// `file_size` is the byte length captured once up front, so this avoids
// seeking to the end and back on every length-prefixed read.
fn remaining_bytes<R: std::io::Seek>(reader: &mut R, file_size: u64) -> Result<u64> {
    let cur = reader.stream_position()?;
    Ok(file_size.saturating_sub(cur))
}

fn read_length<R: std::io::Read>(reader: &mut R, magic: &VersionedMagic) -> Result<u64> {
    match magic {
        VersionedMagic::GgufV1 => Ok(reader.read_u32::<LittleEndian>()? as u64),
        VersionedMagic::GgufV2 | VersionedMagic::GgufV3 => Ok(reader.read_u64::<LittleEndian>()?),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Magic {
    Gguf,
}

impl TryFrom<u32> for Magic {
    type Error = crate::Error;
    fn try_from(value: u32) -> Result<Self> {
        let magic = match value {
            0x46554747 | 0x47475546 => Self::Gguf,
            _ => crate::bail!("unknown magic 0x{value:08x}"),
        };
        Ok(magic)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VersionedMagic {
    GgufV1,
    GgufV2,
    GgufV3,
}

impl VersionedMagic {
    fn read<R: std::io::Read>(reader: &mut R) -> Result<Self> {
        let magic = reader.read_u32::<LittleEndian>()?;
        let magic = Magic::try_from(magic)?;
        let version = reader.read_u32::<LittleEndian>()?;
        let versioned_magic = match (magic, version) {
            (Magic::Gguf, 1) => Self::GgufV1,
            (Magic::Gguf, 2) => Self::GgufV2,
            (Magic::Gguf, 3) => Self::GgufV3,
            _ => crate::bail!("gguf: unsupported magic/version {magic:?}/{version}"),
        };
        Ok(versioned_magic)
    }

    fn length_prefix_size(&self) -> u64 {
        match self {
            Self::GgufV1 => 4,
            Self::GgufV2 | Self::GgufV3 => 8,
        }
    }
}

#[derive(Debug)]
pub struct TensorInfo {
    pub ggml_dtype: GgmlDType,
    pub shape: crate::Shape,
    pub offset: u64,
}

impl TensorInfo {
    pub fn read<R: std::io::Seek + std::io::Read>(
        &self,
        reader: &mut R,
        tensor_data_offset: u64,
        device: &Device,
    ) -> Result<QTensor> {
        let tensor_elems = self.shape.elem_count();
        let block_size = self.ggml_dtype.block_size();
        if !tensor_elems.is_multiple_of(block_size) {
            crate::bail!(
            "the number of elements {tensor_elems} is not divisible by the block size {block_size}"
        )
        }
        let size_in_bytes = tensor_elems / block_size * self.ggml_dtype.type_size();
        let tensor_start = tensor_data_offset.saturating_add(self.offset);
        let file_size = reader.seek(std::io::SeekFrom::End(0))?;
        let remaining = file_size.saturating_sub(tensor_start);
        if size_in_bytes as u64 > remaining {
            crate::bail!(
                "tensor needs {size_in_bytes} bytes at offset {tensor_start}, only {remaining} remaining in file"
            )
        }
        let mut raw_data = vec![0u8; size_in_bytes];
        reader.seek(std::io::SeekFrom::Start(tensor_start))?;
        reader.read_exact(&mut raw_data)?;
        super::ggml_file::qtensor_from_ggml(
            self.ggml_dtype,
            &raw_data,
            self.shape.dims().to_vec(),
            device,
        )
    }

    /// No-copy / mmap-backed twin of [`TensorInfo::read`]. Instead of `read_exact`-ing the tensor's
    /// bytes into an owned `Vec`, it references them *in place* inside `mmap`:
    ///   * on the CPU the blocks are wrapped by `QMmap` and never copied resident -- the OS pages
    ///     the mapped GGUF in on access and evicts it under pressure, so a model larger than RAM
    ///     runs (antirez ds4_ssd, "RAM as a speed spectrum");
    ///   * every other backend stages weights in its own device buffer regardless, so it borrows
    ///     the mmap slice directly as the upload source (`qtensor_from_ggml`) -- still no resident
    ///     intermediate `Vec`. (CUDA-UMA no-copy upload on coherent devices is the documented
    ///     follow-up; see `cuda_backend::device` `is_unified`/`cuMemPrefetchAsync`.)
    ///
    /// A region whose absolute address is not aligned for the dtype's block type (only possible
    /// with a pathological `general.alignment`) falls back to an owned, naturally-aligned copy on
    /// the CPU -- correctness over the no-copy fast path; the loader never reads misaligned memory.
    /// Byte range of this tensor inside the mapping, bounds-checked in u64 before narrowing.
    fn mmap_range(&self, mmap_len: usize, tensor_data_offset: u64) -> Result<(usize, usize)> {
        let tensor_elems = self.shape.elem_count();
        let block_size = self.ggml_dtype.block_size();
        if !tensor_elems.is_multiple_of(block_size) {
            crate::bail!(
            "the number of elements {tensor_elems} is not divisible by the block size {block_size}"
        )
        }
        let size_in_bytes = tensor_elems / block_size * self.ggml_dtype.type_size();
        let start = tensor_data_offset
            .checked_add(self.offset)
            .context("gguf mmap: tensor offset overflows u64")?;
        let end = start
            .checked_add(size_in_bytes as u64)
            .context("gguf mmap: tensor extent overflows u64")?;
        if end > mmap_len as u64 {
            crate::bail!(
                "gguf mmap: tensor data [{start}, {end}) is out of bounds of the {mmap_len}-byte mapping"
            )
        }
        Ok((start as usize, end as usize))
    }

    /// blake3 of this tensor's bytes inside the mapping.
    pub fn digest(&self, mmap: &Arc<memmap2::Mmap>, tensor_data_offset: u64) -> Result<[u8; 32]> {
        let (start, end) = self.mmap_range(mmap.len(), tensor_data_offset)?;
        Ok(*blake3::hash(&mmap[start..end]).as_bytes())
    }

    /// Like [`Self::read_mmap`], but a tensor already resident under the same identity returns
    /// a handle onto that storage instead of a second copy (see [`crate::resident`]).
    ///
    /// `file` is the shard's identity (inode, size, mtime): the same file and byte range is the same
    /// tensor, found without hashing. On a non-CPU device a miss falls back to the blake3 of
    /// the bytes (`digest`, when already known from a `Sidecar`), which finds identical bytes in
    /// a different file. On the CPU there is no fallback: hashing would fault the file in.
    pub fn read_mmap_shared(
        &self,
        mmap: &Arc<memmap2::Mmap>,
        tensor_data_offset: u64,
        device: &Device,
        file: Option<crate::resident::FileId>,
        digest: Option<[u8; 32]>,
    ) -> Result<QTensor> {
        use crate::resident::Identity;
        let (start, end) = self.mmap_range(mmap.len(), tensor_data_offset)?;
        let fast = file.map(|file| Identity::File {
            file,
            offset: start as u64,
            len: (end - start) as u64,
        });
        let meta = crate::resident::Meta::new(self.ggml_dtype, self.shape.dims(), device);
        let storage = crate::resident::quantized().share(
            fast,
            meta,
            || {
                if device.is_cpu() {
                    return Ok(None);
                }
                Ok(Some(Identity::Content(match digest {
                    Some(d) => d,
                    None => *blake3::hash(&mmap[start..end]).as_bytes(),
                })))
            },
            || {
                let t = self.read_mmap(mmap, tensor_data_offset, device)?;
                Ok(t.storage_arc().clone())
            },
        )?;
        Ok(QTensor::from_shared(storage, self.shape.clone()))
    }

    pub fn read_mmap(
        &self,
        mmap: &Arc<memmap2::Mmap>,
        tensor_data_offset: u64,
        device: &Device,
    ) -> Result<QTensor> {
        let tensor_elems = self.shape.elem_count();
        let block_size = self.ggml_dtype.block_size();
        if !tensor_elems.is_multiple_of(block_size) {
            crate::bail!(
            "the number of elements {tensor_elems} is not divisible by the block size {block_size}"
        )
        }
        let n_blocks = tensor_elems / block_size;
        let size_in_bytes = n_blocks * self.ggml_dtype.type_size();
        // Bounds-check in u64 *before* narrowing to usize: `self.offset` comes straight from the
        // (untrusted) GGUF header, so a crafted file could otherwise overflow the add and alias an
        // in-bounds-looking slice. Fail closed on overflow or out-of-range -- exactly like the
        // resident path's seek + read_exact rejects a bad offset.
        let start_u64 = tensor_data_offset
            .checked_add(self.offset)
            .context("gguf mmap: tensor offset overflows u64")?;
        let end_u64 = start_u64
            .checked_add(size_in_bytes as u64)
            .context("gguf mmap: tensor extent overflows u64")?;
        if end_u64 > mmap.len() as u64 {
            crate::bail!(
                "gguf mmap: tensor data [{start_u64}, {end_u64}) is out of bounds of the {}-byte mapping",
                mmap.len()
            )
        }
        let start = start_u64 as usize;
        let end = end_u64 as usize;
        let dims = self.shape.dims().to_vec();
        match device {
            Device::Cpu => {
                // No-copy only when the mapped region is correctly aligned for the block type
                // (page-aligned base + 32-aligned GGUF offsets satisfy this for every real model).
                let addr = mmap.as_ptr() as usize + start;
                if addr.is_multiple_of(self.ggml_dtype.block_align()) {
                    let storage = super::QStorage::Cpu(self.ggml_dtype.from_mmap(
                        mmap.clone(),
                        start,
                        n_blocks,
                    ));
                    QTensor::new(storage, dims)
                } else {
                    super::ggml_file::qtensor_from_ggml(
                        self.ggml_dtype,
                        &mmap[start..end],
                        dims,
                        device,
                    )
                }
            }
            _ => super::ggml_file::qtensor_from_ggml_ex(
                self.ggml_dtype,
                &mmap[start..end],
                dims,
                device,
                true,
            ),
        }
    }

    /// Disk-streaming twin for a stacked MoE expert bank (`[n_experts, n, k]`). Instead of reading
    /// the whole bank resident, returns a `QStorage::Stream` that keeps the bank on `path` and preads
    /// one expert's `[n, k]` slice on demand through the pin/LRU cache (see `expert_stream`). Only
    /// valid for a rank-3 tensor on CPU; the caller falls back to `read` for anything else.
    pub fn read_stream(
        &self,
        path: &std::path::Path,
        tensor_data_offset: u64,
        name: &str,
    ) -> Result<QTensor> {
        let dims = self.shape.dims();
        if dims.len() != 3 {
            crate::bail!(
                "read_stream: expected a rank-3 expert bank, got shape {:?}",
                self.shape
            )
        }
        let (n_experts, n, k) = (dims[0], dims[1], dims[2]);
        let block_size = self.ggml_dtype.block_size();
        let per_expert_elems = n * k;
        if !per_expert_elems.is_multiple_of(block_size) {
            crate::bail!(
                "read_stream: per-expert elems {per_expert_elems} not divisible by block size {block_size}"
            )
        }
        let expert_bytes = per_expert_elems / block_size * self.ggml_dtype.type_size();
        let base_offset = tensor_data_offset.saturating_add(self.offset);
        let bank = super::expert_stream::ExpertStreamBank::open(
            name.to_string(),
            path,
            base_offset,
            expert_bytes,
            n_experts,
            self.ggml_dtype,
            n,
            k,
        )?;
        QTensor::new(super::QStorage::Stream(bank), self.shape.dims().to_vec())
    }
}

#[derive(Debug)]
pub struct Content {
    pub magic: VersionedMagic,
    pub metadata: HashMap<String, Value>,
    pub tensor_infos: HashMap<String, TensorInfo>,
    pub tensor_data_offset: u64,
}

fn read_string<R: std::io::Read + std::io::Seek>(
    reader: &mut R,
    magic: &VersionedMagic,
    file_size: u64,
) -> Result<String> {
    let len = read_length(reader, magic)?;
    if len > GGUF_MAX_STRING_LENGTH {
        crate::bail!("gguf: string length {len} exceeds max {GGUF_MAX_STRING_LENGTH}")
    }
    let remaining = remaining_bytes(reader, file_size)?;
    if len > remaining {
        crate::bail!("gguf: string length {len} exceeds remaining file bytes {remaining}")
    }
    let mut v = vec![0u8; len as usize];
    reader.read_exact(&mut v)?;
    // GGUF strings are supposed to be non-null terminated but in practice this happens.
    while let Some(0) = v.last() {
        v.pop();
    }
    // GGUF strings are utf8 encoded but there are cases that don't seem to be valid.
    Ok(String::from_utf8_lossy(&v).into_owned())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ValueType {
    // The value is a 8-bit unsigned integer.
    U8,
    // The value is a 8-bit signed integer.
    I8,
    // The value is a 16-bit unsigned little-endian integer.
    U16,
    // The value is a 16-bit signed little-endian integer.
    I16,
    // The value is a 32-bit unsigned little-endian integer.
    U32,
    // The value is a 32-bit signed little-endian integer.
    I32,
    // The value is a 64-bit unsigned little-endian integer.
    U64,
    // The value is a 64-bit signed little-endian integer.
    I64,
    // The value is a 32-bit IEEE754 floating point number.
    F32,
    // The value is a 64-bit IEEE754 floating point number.
    F64,
    // The value is a boolean.
    // 1-byte value where 0 is false and 1 is true.
    // Anything else is invalid, and should be treated as either the model being invalid or the reader being buggy.
    Bool,
    // The value is a UTF-8 non-null-terminated string, with length prepended.
    String,
    // The value is an array of other values, with the length and type prepended.
    // Arrays can be nested, and the length of the array is the number of elements in the array, not the number of bytes.
    Array,
}

#[derive(Debug, Clone)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    String(String),
    Array(Vec<Value>),
}

impl Value {
    pub fn value_type(&self) -> ValueType {
        match self {
            Self::U8(_) => ValueType::U8,
            Self::I8(_) => ValueType::I8,
            Self::U16(_) => ValueType::U16,
            Self::I16(_) => ValueType::I16,
            Self::U32(_) => ValueType::U32,
            Self::I32(_) => ValueType::I32,
            Self::U64(_) => ValueType::U64,
            Self::I64(_) => ValueType::I64,
            Self::F32(_) => ValueType::F32,
            Self::F64(_) => ValueType::F64,
            Self::Bool(_) => ValueType::Bool,
            Self::String(_) => ValueType::String,
            Self::Array(_) => ValueType::Array,
        }
    }

    pub fn to_u8(&self) -> Result<u8> {
        match self {
            Self::U8(v) => Ok(*v),
            v => crate::bail!("not a u8 {v:?}"),
        }
    }

    pub fn to_i8(&self) -> Result<i8> {
        match self {
            Self::I8(v) => Ok(*v),
            v => crate::bail!("not a i8 {v:?}"),
        }
    }

    pub fn to_u16(&self) -> Result<u16> {
        match self {
            Self::U16(v) => Ok(*v),
            v => crate::bail!("not a u16 {v:?}"),
        }
    }

    pub fn to_i16(&self) -> Result<i16> {
        match self {
            Self::I16(v) => Ok(*v),
            v => crate::bail!("not a i16 {v:?}"),
        }
    }

    pub fn to_u32(&self) -> Result<u32> {
        match self {
            Self::U32(v) => Ok(*v),
            v => crate::bail!("not a u32 {v:?}"),
        }
    }

    pub fn to_i32(&self) -> Result<i32> {
        match self {
            Self::I32(v) => Ok(*v),
            v => crate::bail!("not a i32 {v:?}"),
        }
    }

    /// This will also automatically upcast any integral types which will not truncate.
    pub fn to_u64(&self) -> Result<u64> {
        match self {
            Self::U64(v) => Ok(*v),
            // Autoupcast cases here
            Self::U8(v) => Ok(*v as u64),
            Self::U16(v) => Ok(*v as u64),
            Self::U32(v) => Ok(*v as u64),
            Self::Bool(v) => Ok(*v as u64),
            v => crate::bail!("not a u64 or upcastable to u64 {v:?}"),
        }
    }

    pub fn to_i64(&self) -> Result<i64> {
        match self {
            Self::I64(v) => Ok(*v),
            v => crate::bail!("not a i64 {v:?}"),
        }
    }

    pub fn to_f32(&self) -> Result<f32> {
        match self {
            Self::F32(v) => Ok(*v),
            v => crate::bail!("not a f32 {v:?}"),
        }
    }

    pub fn to_f64(&self) -> Result<f64> {
        match self {
            Self::F64(v) => Ok(*v),
            v => crate::bail!("not a f64 {v:?}"),
        }
    }

    pub fn to_bool(&self) -> Result<bool> {
        match self {
            Self::Bool(v) => Ok(*v),
            v => crate::bail!("not a bool {v:?}"),
        }
    }

    pub fn to_vec(&self) -> Result<&Vec<Value>> {
        match self {
            Self::Array(v) => Ok(v),
            v => crate::bail!("not a vec {v:?}"),
        }
    }

    pub fn to_string(&self) -> Result<&String> {
        match self {
            Self::String(v) => Ok(v),
            v => crate::bail!("not a string {v:?}"),
        }
    }

    fn read<R: std::io::Read + std::io::Seek>(
        reader: &mut R,
        value_type: ValueType,
        magic: &VersionedMagic,
        depth: usize,
        file_size: u64,
    ) -> Result<Self> {
        if depth > GGUF_MAX_VALUE_DEPTH {
            crate::bail!("gguf: value nesting depth exceeds max {GGUF_MAX_VALUE_DEPTH}")
        }
        let v = match value_type {
            ValueType::U8 => Self::U8(reader.read_u8()?),
            ValueType::I8 => Self::I8(reader.read_i8()?),
            ValueType::U16 => Self::U16(reader.read_u16::<LittleEndian>()?),
            ValueType::I16 => Self::I16(reader.read_i16::<LittleEndian>()?),
            ValueType::U32 => Self::U32(reader.read_u32::<LittleEndian>()?),
            ValueType::I32 => Self::I32(reader.read_i32::<LittleEndian>()?),
            ValueType::U64 => Self::U64(reader.read_u64::<LittleEndian>()?),
            ValueType::I64 => Self::I64(reader.read_i64::<LittleEndian>()?),
            ValueType::F32 => Self::F32(reader.read_f32::<LittleEndian>()?),
            ValueType::F64 => Self::F64(reader.read_f64::<LittleEndian>()?),
            ValueType::Bool => match reader.read_u8()? {
                0 => Self::Bool(false),
                1 => Self::Bool(true),
                b => crate::bail!("unexpected bool value {b}"),
            },
            ValueType::String => Self::String(read_string(reader, magic, file_size)?),
            ValueType::Array => {
                let value_type = reader.read_u32::<LittleEndian>()?;
                let value_type = ValueType::from_u32(value_type)?;
                let len = read_length(reader, magic)?;
                if len > GGUF_MAX_ARRAY_ELEMENTS {
                    crate::bail!("gguf: array length {len} exceeds max {GGUF_MAX_ARRAY_ELEMENTS}")
                }
                let needed = len.saturating_mul(value_type.min_disk_size(magic));
                let remaining = remaining_bytes(reader, file_size)?;
                if needed > remaining {
                    crate::bail!(
                        "gguf: array of {len} elements needs at least {needed} bytes, only {remaining} remaining"
                    )
                }
                let mut vs = Vec::new();
                for _ in 0..len {
                    vs.push(Value::read(
                        reader,
                        value_type,
                        magic,
                        depth + 1,
                        file_size,
                    )?)
                }
                Self::Array(vs)
            }
        };
        Ok(v)
    }

    fn write<W: std::io::Write>(&self, w: &mut W) -> Result<()> {
        match self {
            &Self::U8(v) => w.write_u8(v)?,
            &Self::I8(v) => w.write_i8(v)?,
            &Self::U16(v) => w.write_u16::<LittleEndian>(v)?,
            &Self::I16(v) => w.write_i16::<LittleEndian>(v)?,
            &Self::U32(v) => w.write_u32::<LittleEndian>(v)?,
            &Self::I32(v) => w.write_i32::<LittleEndian>(v)?,
            &Self::U64(v) => w.write_u64::<LittleEndian>(v)?,
            &Self::I64(v) => w.write_i64::<LittleEndian>(v)?,
            &Self::F32(v) => w.write_f32::<LittleEndian>(v)?,
            &Self::F64(v) => w.write_f64::<LittleEndian>(v)?,
            &Self::Bool(v) => w.write_u8(u8::from(v))?,
            Self::String(v) => write_string(w, v.as_str())?,
            Self::Array(v) => {
                // The `Value` type does not enforce that all the values in an Array have the same
                // type.
                let value_type = if v.is_empty() {
                    // Doesn't matter, the array is empty.
                    ValueType::U32
                } else {
                    let value_type: std::collections::HashSet<_> =
                        v.iter().map(|elem| elem.value_type()).collect();
                    if value_type.len() != 1 {
                        crate::bail!("multiple value-types in the same array {value_type:?}")
                    }
                    value_type.into_iter().next().context("empty value_type")?
                };
                w.write_u32::<LittleEndian>(value_type.to_u32())?;
                w.write_u64::<LittleEndian>(v.len() as u64)?;
                for elem in v.iter() {
                    elem.write(w)?
                }
            }
        }
        Ok(())
    }
}

impl ValueType {
    fn from_u32(v: u32) -> Result<Self> {
        let v = match v {
            0 => Self::U8,
            1 => Self::I8,
            2 => Self::U16,
            3 => Self::I16,
            4 => Self::U32,
            5 => Self::I32,
            6 => Self::F32,
            7 => Self::Bool,
            8 => Self::String,
            9 => Self::Array,
            10 => Self::U64,
            11 => Self::I64,
            12 => Self::F64,
            v => crate::bail!("unrecognized value-type {v:#08x}"),
        };
        Ok(v)
    }

    fn to_u32(self) -> u32 {
        match self {
            Self::U8 => 0,
            Self::I8 => 1,
            Self::U16 => 2,
            Self::I16 => 3,
            Self::U32 => 4,
            Self::I32 => 5,
            Self::F32 => 6,
            Self::Bool => 7,
            Self::String => 8,
            Self::Array => 9,
            Self::U64 => 10,
            Self::I64 => 11,
            Self::F64 => 12,
        }
    }

    /// Minimum on-disk size of one value of this type, used to reject array
    /// lengths that exceed the remaining file size before allocating.
    fn min_disk_size(&self, magic: &VersionedMagic) -> u64 {
        match self {
            Self::U8 | Self::I8 | Self::Bool => 1,
            Self::U16 | Self::I16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
            Self::U64 | Self::I64 | Self::F64 => 8,
            Self::String => magic.length_prefix_size(),
            Self::Array => 4 + magic.length_prefix_size(),
        }
    }
}

impl Content {
    pub fn read<R: std::io::Seek + std::io::Read>(reader: &mut R) -> Result<Self> {
        // Capture the file size once so the bounds checks below don't have to
        // seek to the end and back on every length-prefixed read.
        let start = reader.stream_position()?;
        let file_size = reader.seek(std::io::SeekFrom::End(0))?;
        reader.seek(std::io::SeekFrom::Start(start))?;

        let magic = VersionedMagic::read(reader)?;
        let tensor_count = read_length(reader, &magic)?;
        let metadata_kv_count = read_length(reader, &magic)?;

        if tensor_count > GGUF_MAX_ARRAY_ELEMENTS {
            crate::bail!("gguf: tensor_count {tensor_count} exceeds max {GGUF_MAX_ARRAY_ELEMENTS}")
        }
        if metadata_kv_count > GGUF_MAX_ARRAY_ELEMENTS {
            crate::bail!(
                "gguf: metadata_kv_count {metadata_kv_count} exceeds max {GGUF_MAX_ARRAY_ELEMENTS}"
            )
        }

        // Reject header-declared counts that can't fit in the file at minimum size.
        // Per-entry minima: a metadata kv is at least `key_len_prefix + u32 value_type
        // + 1 byte value`; a tensor info is at least `name_len_prefix + u32 n_dims
        // + u32 dtype + u64 offset`.
        let prefix = magic.length_prefix_size();
        let min_per_kv = prefix + 4 + 1;
        let min_per_tensor = prefix + 4 + 4 + 8;
        let needed = metadata_kv_count
            .saturating_mul(min_per_kv)
            .saturating_add(tensor_count.saturating_mul(min_per_tensor));
        let remaining = remaining_bytes(reader, file_size)?;
        if needed > remaining {
            crate::bail!(
                "gguf: header declares {tensor_count} tensors and {metadata_kv_count} metadata entries, needs at least {needed} bytes, only {remaining} remaining"
            )
        }

        let mut metadata = HashMap::new();
        for _idx in 0..metadata_kv_count {
            let key = read_string(reader, &magic, file_size)?;
            let value_type = reader.read_u32::<LittleEndian>()?;
            let value_type = ValueType::from_u32(value_type)?;
            let value = Value::read(reader, value_type, &magic, 0, file_size)?;
            metadata.insert(key, value);
        }
        let mut tensor_infos = HashMap::new();
        let mut all_offsets = Vec::with_capacity(tensor_count as usize);
        for _idx in 0..tensor_count {
            let tensor_name = read_string(reader, &magic, file_size)?;
            let n_dimensions = reader.read_u32::<LittleEndian>()?;
            if n_dimensions > GGUF_MAX_TENSOR_DIMS {
                crate::bail!(
                    "gguf: tensor '{tensor_name}' has {n_dimensions} dimensions, max is {GGUF_MAX_TENSOR_DIMS}"
                )
            }

            let mut dimensions: Vec<usize> = match magic {
                VersionedMagic::GgufV1 => {
                    let mut dimensions = vec![0; n_dimensions as usize];
                    reader.read_u32_into::<LittleEndian>(&mut dimensions)?;
                    dimensions.into_iter().map(|c| c as usize).collect()
                }
                VersionedMagic::GgufV2 | VersionedMagic::GgufV3 => {
                    let mut dimensions = vec![0; n_dimensions as usize];
                    reader.read_u64_into::<LittleEndian>(&mut dimensions)?;
                    dimensions.into_iter().map(|c| c as usize).collect()
                }
            };

            dimensions.reverse();
            let ggml_dtype_u32 = reader.read_u32::<LittleEndian>()?;
            let offset = reader.read_u64::<LittleEndian>()?;
            all_offsets.push(offset);
            // Skip the still-unsupported integer GGML types I8=24, I16=25, I64=27 (auxiliary
            // index tensors with no `GgmlDType`): record nothing, stay aligned, don't hard-fail.
            // I32=26 IS supported (`GgmlDType::I32`) and IS requested by DeepSeek-V4's hash-routing
            // `ffn_gate_tid2eid` table, so it must fall through to be recorded in `tensor_infos`.
            if matches!(ggml_dtype_u32, 24 | 25 | 27) {
                continue;
            }
            let ggml_dtype = GgmlDType::from_u32(ggml_dtype_u32)?;
            tensor_infos.insert(
                tensor_name,
                TensorInfo {
                    shape: crate::Shape::from(dimensions),
                    offset,
                    ggml_dtype,
                },
            );
        }
        let position = reader.stream_position()?;
        let alignment = match metadata.get("general.alignment") {
            Some(Value::U8(v)) => *v as u64,
            Some(Value::U16(v)) => *v as u64,
            Some(Value::U32(v)) => *v as u64,
            Some(Value::I8(v)) if *v >= 0 => *v as u64,
            Some(Value::I16(v)) if *v >= 0 => *v as u64,
            Some(Value::I32(v)) if *v >= 0 => *v as u64,
            _ => DEFAULT_ALIGNMENT,
        };
        let alignment = alignment.max(1);
        let tensor_data_offset = position.div_ceil(alignment) * alignment;
        remap_legacy_q2_0_tensors(
            &mut tensor_infos,
            &mut all_offsets,
            &metadata,
            file_size.saturating_sub(tensor_data_offset),
            alignment,
        );
        Ok(Self {
            magic,
            metadata,
            tensor_infos,
            tensor_data_offset,
        })
    }

    pub fn tensor<R: std::io::Seek + std::io::Read>(
        &self,
        reader: &mut R,
        name: &str,
        device: &Device,
    ) -> Result<QTensor> {
        let tensor_info = match self.tensor_infos.get(name) {
            Some(tensor_info) => tensor_info,
            None => crate::bail!("cannot find tensor info for {name}"),
        };
        tensor_info.read(reader, self.tensor_data_offset, device)
    }

    /// mmap the whole GGUF at `path`, parse the header from the mapped bytes, and return the parsed
    /// [`Content`] together with the live mapping. Tensor *data* is not touched here -- call
    /// [`Content::tensor_mmap`] per tensor to reference (CPU: no-copy) or stage (GPU) it from `mmap`.
    /// This is the loader seam for running models larger than RAM: only the header (KB) is read up
    /// front; weights are demand-paged from the mapping as the forward pass touches them.
    pub fn read_mmap<P: AsRef<std::path::Path>>(path: P) -> Result<(Self, Arc<memmap2::Mmap>)> {
        let file = std::fs::File::open(path)?;
        // SAFETY: same contract as `MmapedSafetensors` / `MmapedFile` in `safetensors.rs` -- a
        // read-only weights file mapped read-only; we never mutate it and keep it alive via `Arc`.
        let mmap = unsafe { memmap2::MmapOptions::new().map(&file)? };
        let content = {
            let mut cursor = std::io::Cursor::new(&mmap[..]);
            Self::read(&mut cursor)?
        };
        Ok((content, Arc::new(mmap)))
    }

    /// Load one tensor by name, referencing its bytes in `mmap` (from [`Content::read_mmap`])
    /// instead of reading them into an owned buffer. See [`TensorInfo::read_mmap`] for the
    /// per-device copy / no-copy policy.
    pub fn tensor_mmap(
        &self,
        mmap: &Arc<memmap2::Mmap>,
        name: &str,
        device: &Device,
    ) -> Result<QTensor> {
        let tensor_info = match self.tensor_infos.get(name) {
            Some(tensor_info) => tensor_info,
            None => crate::bail!("cannot find tensor info for {name}"),
        };
        tensor_info.read_mmap(mmap, self.tensor_data_offset, device)
    }

    /// Load a stacked expert bank as a disk-streaming `QTensor` (see [`TensorInfo::read_stream`]).
    pub fn tensor_stream(&self, path: &std::path::Path, name: &str) -> Result<QTensor> {
        let tensor_info = match self.tensor_infos.get(name) {
            Some(tensor_info) => tensor_info,
            None => crate::bail!("cannot find tensor info for {name}"),
        };
        tensor_info.read_stream(path, self.tensor_data_offset, name)
    }
}

const LEGACY_PQ2_0_VERSION_CUTOFF: u64 = 7;

fn remap_legacy_q2_0_tensors(
    tensor_infos: &mut HashMap<String, TensorInfo>,
    all_offsets: &mut [u64],
    metadata: &HashMap<String, Value>,
    data_end: u64,
    alignment: u64,
) {
    if !tensor_infos
        .values()
        .any(|t| t.ggml_dtype == GgmlDType::Q2_0)
    {
        return;
    }
    all_offsets.sort_unstable();
    let pq2_blck = super::iq_quants::QK_PQ2_0;
    let pq2_type_bytes = GgmlDType::PQ2_0.type_size() as u64;
    let q2_blck = super::iq_quants::QK2_0;
    let q2_type_bytes = GgmlDType::Q2_0.type_size() as u64;

    let mut legacy_file = match metadata.get("prism.hadamard.version") {
        Some(Value::U8(v)) => (*v as u64) < LEGACY_PQ2_0_VERSION_CUTOFF,
        Some(Value::U16(v)) => (*v as u64) < LEGACY_PQ2_0_VERSION_CUTOFF,
        Some(Value::U32(v)) => (*v as u64) < LEGACY_PQ2_0_VERSION_CUTOFF,
        Some(Value::U64(v)) => *v < LEGACY_PQ2_0_VERSION_CUTOFF,
        Some(Value::I32(v)) if *v > 0 => (*v as u64) < LEGACY_PQ2_0_VERSION_CUTOFF,
        Some(Value::I64(v)) if *v > 0 => (*v as u64) < LEGACY_PQ2_0_VERSION_CUTOFF,
        _ => false,
    };

    for info in tensor_infos.values_mut() {
        if info.ggml_dtype != GgmlDType::Q2_0 {
            continue;
        }
        let elem_count = info.shape.elem_count();
        let ne0 = info.shape.dims().last().copied().unwrap_or(0);
        if elem_count == 0 || !ne0.is_multiple_of(pq2_blck) || !elem_count.is_multiple_of(pq2_blck)
        {
            continue;
        }
        let next_idx = all_offsets.partition_point(|&o| o <= info.offset);
        let next_offset = all_offsets.get(next_idx).copied().unwrap_or(data_end);
        let span = next_offset.saturating_sub(info.offset);
        let pq2_bytes = ((elem_count / pq2_blck) as u64) * pq2_type_bytes;
        let q2_bytes = ((elem_count / q2_blck) as u64) * q2_type_bytes;
        if span >= pq2_bytes && span < q2_bytes {
            info.ggml_dtype = GgmlDType::PQ2_0;
            legacy_file = true;
        }
    }

    if legacy_file {
        for info in tensor_infos.values_mut() {
            if info.ggml_dtype != GgmlDType::Q2_0 {
                continue;
            }
            let elem_count = info.shape.elem_count();
            let ne0 = info.shape.dims().last().copied().unwrap_or(0);
            if elem_count == 0
                || !ne0.is_multiple_of(pq2_blck)
                || !elem_count.is_multiple_of(pq2_blck)
            {
                continue;
            }
            let next_idx = all_offsets.partition_point(|&o| o <= info.offset);
            let next_offset = all_offsets.get(next_idx).copied().unwrap_or(data_end);
            let span = next_offset.saturating_sub(info.offset);
            let pq2_bytes = ((elem_count / pq2_blck) as u64) * pq2_type_bytes;
            let pq2_padded = pq2_bytes.div_ceil(alignment) * alignment;
            if span == pq2_bytes || span == pq2_padded {
                info.ggml_dtype = GgmlDType::PQ2_0;
            }
        }
    }
}

fn write_string<W: std::io::Write>(w: &mut W, str: &str) -> Result<()> {
    let bytes = str.as_bytes();
    w.write_u64::<LittleEndian>(bytes.len() as u64)?;
    w.write_all(bytes)?;
    Ok(())
}

pub fn write<W: std::io::Seek + std::io::Write>(
    w: &mut W,
    metadata: &[(&str, &Value)],
    tensors: &[(&str, &QTensor)],
) -> Result<()> {
    w.write_u32::<LittleEndian>(0x46554747)?;
    w.write_u32::<LittleEndian>(2)?; // version 2.
    w.write_u64::<LittleEndian>(tensors.len() as u64)?;
    w.write_u64::<LittleEndian>(metadata.len() as u64)?;
    for (name, value) in metadata.iter() {
        write_string(w, name)?;
        w.write_u32::<LittleEndian>(value.value_type().to_u32())?;
        value.write(w)?;
    }
    let mut offset = 0usize;
    let mut offsets = Vec::with_capacity(tensors.len());
    for (name, tensor) in tensors.iter() {
        write_string(w, name)?;
        let dims = tensor.shape().dims();
        w.write_u32::<LittleEndian>(dims.len() as u32)?;
        for &dim in dims.iter().rev() {
            w.write_u64::<LittleEndian>(dim as u64)?;
        }
        w.write_u32::<LittleEndian>(tensor.dtype().to_u32())?;
        w.write_u64::<LittleEndian>(offset as u64)?;
        offsets.push(offset);
        let size_in_bytes = tensor.storage_size_in_bytes();
        let padding = 31 - (31 + size_in_bytes) % 32;
        offset += size_in_bytes + padding;
    }
    let pos = w.stream_position()? as usize;
    let padding = 31 - (31 + pos) % 32;
    w.write_all(&vec![0u8; padding])?;
    let tensor_start_pos = w.stream_position()? as usize;
    for (offset, (_name, tensor)) in offsets.iter().zip(tensors.iter()) {
        let pos = w.stream_position()? as usize;
        if tensor_start_pos + offset != pos {
            crate::bail!(
                "internal error, unexpected current position {tensor_start_pos} {offset} {pos}"
            )
        }
        let data = tensor.data()?;
        let size_in_bytes = data.len();
        w.write_all(&data)?;
        let padding = 31 - (31 + size_in_bytes) % 32;
        w.write_all(&vec![0u8; padding])?;
    }
    Ok(())
}

#[cfg(test)]
mod bonsai_load_tests {
    use super::{Content, Value};
    use crate::quantized::iq_quants::{BlockPQ2_0, QK_PQ2_0};
    use crate::quantized::k_quants::GgmlType;
    use crate::quantized::GgmlDType;
    use crate::Device;

    // End-to-end load of the real Ternary-Bonsai-2-27B-PQ2_0.gguf (env-gated): parse the
    // metadata, check the prism.hadamard contract keys are present, resolve the PQ2_0
    // embedding/head tensors, and decode token_embd's first 16 blocks bit-exactly against
    // the ProCreations C reference fixture shared with the iq_quants KAT.
    #[test]
    fn bonsai_pq2_gguf_loads() {
        let path = std::env::var("BONSAI_PQ2_GGUF").unwrap_or_default();
        if path.is_empty() {
            eprintln!("skipped: set BONSAI_PQ2_GGUF to the 27B PQ2_0 gguf");
            return;
        }
        let (gguf, mmap) = Content::read_mmap(&path).unwrap();

        match gguf.metadata.get("general.architecture").unwrap() {
            Value::String(arch) => assert_eq!(arch, "qwen35"),
            v => panic!("general.architecture is {v:?}, not a string"),
        }
        for key in [
            "prism.hadamard.version",
            "prism.hadamard.block_size",
            "prism.hadamard.transform",
            "prism.hadamard.axis",
            "prism.hadamard.sign_mode",
            "prism.hadamard.sign_widths",
            "prism.hadamard.sign_values",
            "prism.hadamard.weight_names",
            "prism.hadamard.inverse_weight_names",
        ] {
            assert!(gguf.metadata.contains_key(key), "missing required {key}");
        }
        assert_eq!(gguf.tensor_infos.len(), 851);

        let embd = gguf
            .tensor_mmap(&mmap, "token_embd.weight", &Device::Cpu)
            .unwrap();
        assert_eq!(embd.dtype(), GgmlDType::PQ2_0);
        let output = gguf
            .tensor_mmap(&mmap, "output.weight", &Device::Cpu)
            .unwrap();
        assert_eq!(output.dtype(), GgmlDType::PQ2_0);

        const NBLK: usize = 16;
        let bytes = embd.data().unwrap();
        let raw = &bytes[..NBLK * std::mem::size_of::<BlockPQ2_0>()];
        let words = raw.len().div_ceil(16);
        let mut backing: Vec<u128> = vec![0u128; words];
        let dst =
            unsafe { std::slice::from_raw_parts_mut(backing.as_mut_ptr() as *mut u8, words * 16) };
        dst[..raw.len()].copy_from_slice(raw);
        let ptr = backing.as_ptr() as *const u8;
        std::mem::forget(backing);
        let buf = unsafe { Vec::from_raw_parts(ptr as *mut u8, raw.len(), words * 16) };
        let blocks = unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const BlockPQ2_0, NBLK) };
        let mut ys = vec![0f32; NBLK * QK_PQ2_0];
        BlockPQ2_0::to_float(blocks, &mut ys);
        let expected = include_str!("testdata/pq2_real_embd.hex");
        for b in 0..NBLK {
            for j in 0..QK_PQ2_0 {
                let tok = expected
                    .lines()
                    .nth(b)
                    .unwrap()
                    .split_whitespace()
                    .nth(j)
                    .unwrap();
                assert_eq!(
                    ys[b * QK_PQ2_0 + j].to_bits(),
                    u32::from_str_radix(tok, 16).unwrap(),
                    "token_embd block {b} elem {j}"
                );
            }
        }
    }
}
