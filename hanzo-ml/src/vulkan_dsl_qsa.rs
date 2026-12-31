//! Vulkan DSL dispatch extension for packed-u32 FP8 `qsa_gather_paged_kv_fp8` (Wave32 + Wave64).

use crate::vulkan_backend::{VulkanDevice, VulkanStorage};
use crate::Result;

impl VulkanDevice {
    /// Canonical DSL `qsa_gather_paged_kv_fp8` (packed `U32` 4x FP8 E4M3 bytes -> `F32` output,
    /// Wave32 + Wave64).
    #[allow(clippy::too_many_arguments)]
    pub fn qsa_gather_paged_kv_fp8_dsl(
        &self,
        cache_u32: &VulkanStorage,
        scale: &VulkanStorage,
        block_table: &VulkanStorage,
        tokens: &VulkanStorage,
        layout_kind: u32,
        heads: usize,
        dim: usize,
        block_size: usize,
        x_vec: usize,
        n_tokens: usize,
    ) -> Result<VulkanStorage> {
        let out = self.alloc_f32(heads * n_tokens * dim)?;
        let dims = self.upload_u32(&[
            layout_kind,
            heads as u32,
            dim as u32,
            block_size as u32,
            x_vec as u32,
            n_tokens as u32,
        ])?;
        let artifact = self.vk_dsl_name(
            "qsa_gather_paged_kv_fp8_f32",
            "qsa_gather_paged_kv_fp8_f32_p64",
        )?;
        self.dispatch_dsl_tracked(
            artifact,
            &[
                cache_u32.buffer,
                scale.buffer,
                block_table.buffer,
                tokens.buffer,
                out.buffer,
                dims.buffer,
            ],
            &[4],
            (n_tokens as u32, heads as u32, 1),
            n_tokens,
            heads,
        )?;
        Ok(out)
    }
}
