//! Quantized blocks resident on a Vulkan device.
//!
//! The buffer holds the blocks in the one layout the dtype's kernels read (see [`Layout`]), so the
//! decode matvec, the prefill GEMM and the MoE matvec all bind the same resident copy. The host keeps
//! none: on unified-memory parts (Strix Halo) a host copy beside the device copy doubled every weight
//! in the one shared pool. The paths that compute on the CPU (dequantizing a type with no kernel,
//! `data`) copy the blocks back and undo the layout on demand.

use std::borrow::Cow;
use std::sync::Arc;

use super::{GgmlDType, QuantizedType};
use crate::backend::{BackendDevice, BackendStorage};
use crate::{CpuStorage, Layout as TensorLayout, Result, VulkanDevice, VulkanStorage};

/// The bytes of `words`. The device reads the buffer little-endian, as every target host is.
fn view(words: &[u32]) -> &[u8] {
    // SAFETY: u8 has no alignment or validity requirements; the view covers exactly the words.
    unsafe { std::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 4) }
}

fn view_mut(words: &mut [u32]) -> &mut [u8] {
    // SAFETY: as `view`, with the unique borrow of `words` carried over.
    unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr() as *mut u8, words.len() * 4) }
}

/// How a dtype's GGML blocks sit in the device buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Layout {
    /// The GGML bytes unchanged; the kernels byte-address them.
    Raw,
    /// Each block zero-padded at its end to a whole number of u32 words, for kernels that read the
    /// block's fields as aligned words (Q6_K 210 -> 212 B, Q3_K and IQ3_S 110 -> 112 B, ...).
    Padded,
    /// Q8_0 in 9 words: the f16 scale in the low half of word 0, the 32 int8 in words 1..9.
    Q8,
}

impl Layout {
    fn of(dtype: GgmlDType) -> Self {
        match dtype {
            GgmlDType::Q8_0 => Self::Q8,
            GgmlDType::Q6K
            | GgmlDType::Q3K
            | GgmlDType::IQ2_XXS
            | GgmlDType::IQ2_XS
            | GgmlDType::IQ2_S
            | GgmlDType::IQ1_S
            | GgmlDType::IQ1_M
            | GgmlDType::IQ3_XXS
            | GgmlDType::IQ3_S => Self::Padded,
            _ => Self::Raw,
        }
    }

    /// Words per block in the device buffer, for the block layouts.
    fn words(self, dtype: GgmlDType) -> usize {
        match self {
            Self::Q8 => 9,
            _ => dtype.type_size().div_ceil(4),
        }
    }

    /// GGML bytes to device words.
    fn pack(self, bytes: &[u8], dtype: GgmlDType) -> Vec<u32> {
        let size = dtype.type_size();
        match self {
            Self::Raw => {
                let mut words = vec![0u32; bytes.len().div_ceil(4).max(1)];
                view_mut(&mut words)[..bytes.len()].copy_from_slice(bytes);
                words
            }
            Self::Padded => {
                let stride = self.words(dtype);
                let mut words = vec![0u32; bytes.len() / size * stride];
                for (src, dst) in bytes.chunks_exact(size).zip(words.chunks_exact_mut(stride)) {
                    view_mut(dst)[..size].copy_from_slice(src);
                }
                words
            }
            Self::Q8 => {
                let mut words = vec![0u32; bytes.len() / size * 9];
                for (src, dst) in bytes.chunks_exact(size).zip(words.chunks_exact_mut(9)) {
                    dst[0] = u16::from_le_bytes([src[0], src[1]]) as u32;
                    view_mut(&mut dst[1..]).copy_from_slice(&src[2..]);
                }
                words
            }
        }
    }

    /// Device words back to `len` GGML bytes.
    fn unpack(self, words: &[u32], dtype: GgmlDType, len: usize) -> Vec<u8> {
        let size = dtype.type_size();
        let all = view(words);
        match self {
            Self::Raw => all[..len].to_vec(),
            Self::Padded => {
                let stride = self.words(dtype) * 4;
                let mut bytes = Vec::with_capacity(len);
                for blk in all.chunks_exact(stride).take(len / size) {
                    bytes.extend_from_slice(&blk[..size]);
                }
                bytes
            }
            Self::Q8 => {
                let mut bytes = Vec::with_capacity(len);
                for blk in all.chunks_exact(36).take(len / size) {
                    bytes.extend_from_slice(&blk[..2]);
                    bytes.extend_from_slice(&blk[4..36]);
                }
                bytes
            }
        }
    }

    /// Byte stride of one `[hidden]` row in the device buffer.
    fn row_stride_bytes(self, dtype: GgmlDType, hidden: usize) -> usize {
        let nblocks = hidden / dtype.block_size();
        match self {
            Self::Raw => nblocks * dtype.type_size(),
            Self::Padded | Self::Q8 => nblocks * self.words(dtype) * 4,
        }
    }

    /// Unpack `n_ids` rows gathered by `gather_qrows` (each packed into `out_words` u32s)
    /// into contiguous raw GGML bytes ready for `dtype.from_data`.
    fn unpack_gathered_rows(
        self,
        words: &[u32],
        out_words: usize,
        dtype: GgmlDType,
        hidden: usize,
        n_ids: usize,
    ) -> Vec<u8> {
        let row_ggml_bytes = (hidden / dtype.block_size()) * dtype.type_size();
        match self {
            Self::Raw => {
                let mut bytes = Vec::with_capacity(n_ids * row_ggml_bytes);
                for row in words.chunks_exact(out_words).take(n_ids) {
                    bytes.extend_from_slice(&view(row)[..row_ggml_bytes]);
                }
                bytes
            }
            Self::Padded | Self::Q8 => self.unpack(words, dtype, n_ids * row_ggml_bytes),
        }
    }
}

pub struct QVulkanStorage {
    data: Arc<VulkanStorage>,
    dtype: GgmlDType,
    size_in_bytes: usize,
    device: VulkanDevice,
}

impl QVulkanStorage {
    /// Upload `bytes`, GGML blocks of `dtype`, in the layout the dtype's kernels read.
    pub fn new(bytes: &[u8], dtype: GgmlDType, device: &VulkanDevice) -> Result<Self> {
        let words = Layout::of(dtype).pack(bytes, dtype);
        Ok(Self {
            data: Arc::new(device.upload_u32(&words)?),
            dtype,
            size_in_bytes: bytes.len(),
            device: device.clone(),
        })
    }

    /// Zeroed blocks for `elem_count` elements.
    pub fn zeros(elem_count: usize, dtype: GgmlDType, device: &VulkanDevice) -> Result<Self> {
        let bytes = elem_count / dtype.block_size() * dtype.type_size();
        Self::new(&vec![0u8; bytes], dtype, device)
    }

    /// Upload host blocks.
    pub fn from_host(host: &dyn QuantizedType, device: &VulkanDevice) -> Result<Self> {
        // SAFETY: `as_ptr` points at `storage_size_in_bytes` initialized bytes of `host`.
        let bytes =
            unsafe { std::slice::from_raw_parts(host.as_ptr(), host.storage_size_in_bytes()) };
        Self::new(bytes, host.dtype(), device)
    }

    pub fn dtype(&self) -> GgmlDType {
        self.dtype
    }

    pub fn block_size(&self) -> usize {
        self.dtype.block_size()
    }

    pub fn storage_size_in_bytes(&self) -> usize {
        self.size_in_bytes
    }

    pub fn device(&self) -> &VulkanDevice {
        &self.device
    }

    /// The resident blocks, as the quant kernels take them.
    pub fn resident(&self) -> Arc<VulkanStorage> {
        self.data.clone()
    }

    /// The GGML bytes, copied back to the host.
    pub fn bytes(&self) -> Result<Vec<u8>> {
        match self.data.to_cpu_storage()? {
            CpuStorage::U32(words) => {
                Ok(Layout::of(self.dtype).unpack(&words, self.dtype, self.size_in_bytes))
            }
            other => crate::bail!("resident Vulkan blocks are u32, got {:?}", other.dtype()),
        }
    }

    /// Host blocks, for the paths that compute on the CPU.
    pub fn host(&self) -> Result<Box<dyn QuantizedType>> {
        Ok(self.dtype.from_data(Cow::Owned(self.bytes()?)))
    }

    /// Quantized row lookup: gather ONLY the `ids` rows from the resident quantized table on GPU,
    /// dequantize only those rows, and upload the `[n_ids, hidden]` result — avoiding the full-table
    /// FP32 dequantization that otherwise expands a 248K-row vocab table by 1.63+ GiB.
    pub fn embedding(
        &self,
        rows: usize,
        hidden: usize,
        ids: &VulkanStorage,
        ids_l: &TensorLayout,
    ) -> Result<VulkanStorage> {
        let n_ids = ids_l.shape().elem_count();
        if n_ids == 0 {
            return self.device.upload_f32(&[]);
        }
        let layout = Layout::of(self.dtype);
        let row_bytes = layout.row_stride_bytes(self.dtype, hidden);
        let (gathered, out_words) =
            self.device
                .gather_qrows_gpu(&self.data, ids, ids_l, rows, row_bytes)?;
        let raw_bytes =
            layout.unpack_gathered_rows(&gathered, out_words, self.dtype, hidden, n_ids);
        let host = self.dtype.from_data(Cow::Owned(raw_bytes));
        let cpu = host.dequantize(n_ids * hidden)?;
        self.device.storage_from_cpu_storage(&cpu)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i * 37 + 11) as u8).collect()
    }

    #[test]
    fn layouts_round_trip() {
        for dtype in [
            GgmlDType::Q8_0,
            GgmlDType::Q6K,
            GgmlDType::Q3K,
            GgmlDType::IQ3_S,
            GgmlDType::IQ2_XXS,
            GgmlDType::IQ1_M,
            GgmlDType::IQ4_NL,
            GgmlDType::IQ4_XS,
            GgmlDType::Q4_0,
            GgmlDType::Q4K,
            GgmlDType::Q1_0,
            GgmlDType::Q2_0,
            GgmlDType::PQ2_0,
            GgmlDType::PTQ1_0,
            GgmlDType::F32,
        ] {
            let layout = Layout::of(dtype);
            let src = bytes(dtype.type_size() * 7);
            let words = layout.pack(&src, dtype);
            assert_eq!(layout.unpack(&words, dtype, src.len()), src, "{dtype:?}");
        }
    }

    #[test]
    fn q8_matches_the_kernel_layout() {
        let src = bytes(34 * 2);
        let words = Layout::Q8.pack(&src, GgmlDType::Q8_0);
        assert_eq!(words.len(), 18);
        assert_eq!(words[9], u16::from_le_bytes([src[34], src[35]]) as u32);
        assert_eq!(
            words[10],
            u32::from_le_bytes([src[36], src[37], src[38], src[39]])
        );
    }

    #[test]
    fn padded_blocks_start_on_words() {
        let src = bytes(110 * 2);
        let words = Layout::Padded.pack(&src, GgmlDType::IQ3_S);
        assert_eq!(words.len(), 56);
        let second = view(&words[28..]);
        assert_eq!(&second[..110], &src[110..]);
    }

    /// Reference implementation of the GPU `gather_qrows.comp` word gather, verifying that
    /// `Layout::row_stride_bytes` + `Layout::unpack_gathered_rows` recover bit-exact GGML rows
    /// for aligned (Padded/Q8/even Raw) and unaligned (odd-block Raw PQ2_0/Q4_0) embedding tables.
    #[test]
    fn gather_qrows_layout_round_trip() {
        let cases = [
            (GgmlDType::PQ2_0, 256usize), // even nblocks = 2 -> 68 B (17 u32, aligned)
            (GgmlDType::PQ2_0, 128usize), // odd  nblocks = 1 -> 34 B (unaligned!)
            (GgmlDType::Q4_0, 32usize),   // odd  nblocks = 1 -> 18 B (unaligned!)
            (GgmlDType::Q4_0, 64usize),   // even nblocks = 2 -> 36 B (aligned)
            (GgmlDType::Q8_0, 64usize),   // Layout::Q8 -> 72 B (18 u32)
            (GgmlDType::Q4K, 256usize),   // Layout::Raw -> 144 B (36 u32)
            (GgmlDType::Q6K, 256usize),   // Layout::Padded -> 212 B (53 u32)
        ];
        let rows = 13usize;
        let pick = [0usize, 12, 5, 1, 5, 9];
        for (dtype, hidden) in cases {
            let layout = Layout::of(dtype);
            let row_ggml = (hidden / dtype.block_size()) * dtype.type_size();
            let raw = bytes(rows * row_ggml);
            let packed_words = layout.pack(&raw, dtype);
            let packed_bytes = view(&packed_words);
            let row_stride = layout.row_stride_bytes(dtype, hidden);
            let out_words = row_stride.div_ceil(4);
            // Emulate gather_qrows.comp word-for-word.
            let mut gathered = vec![0u32; pick.len() * out_words];
            for (i, &id) in pick.iter().enumerate() {
                if row_stride.is_multiple_of(4) {
                    let src_base = id * out_words;
                    gathered[i * out_words..(i + 1) * out_words]
                        .copy_from_slice(&packed_words[src_base..src_base + out_words]);
                } else {
                    let row_start = id * row_stride;
                    for w_idx in 0..out_words {
                        let bo = w_idx * 4;
                        let mut v = 0u32;
                        for k in 0..4 {
                            if bo + k < row_stride {
                                v |= (packed_bytes[row_start + bo + k] as u32) << (k * 8);
                            }
                        }
                        gathered[i * out_words + w_idx] = v;
                    }
                }
            }
            let unpacked = layout.unpack_gathered_rows(&gathered, out_words, dtype, hidden, pick.len());
            let mut expected = Vec::with_capacity(pick.len() * row_ggml);
            for &id in &pick {
                expected.extend_from_slice(&raw[id * row_ggml..(id + 1) * row_ggml]);
            }
            assert_eq!(unpacked, expected, "dtype={dtype:?} hidden={hidden}");
        }
    }
}
