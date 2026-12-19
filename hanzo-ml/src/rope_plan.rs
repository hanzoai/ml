//! Layout contract for the shared interleaved RoPE DSL kernel.
//! Every size and offset is checked before narrowing for the GPU ABI.
use crate::{Layout, Result};

pub(crate) struct RopePlan {
    pub params: [u32; 8],
    pub grid: (u32, u32, u32),
    pub count: usize,
}

impl RopePlan {
    pub fn new(src: &Layout, cos: &Layout, sin: &Layout, counts: [usize; 3]) -> Result<Self> {
        for (l, limit) in [src, cos, sin].into_iter().zip(counts) {
            let end = l
                .dims()
                .iter()
                .try_fold(1usize, |n, d| n.checked_mul(*d))
                .and_then(|n| n.checked_add(l.start_offset()));
            if !matches!(end,Some(e) if e<=limit && u32::try_from(e).is_ok()) || !l.is_contiguous()
            {
                crate::bail!("rope_i requires an in-bounds contiguous u32 layout")
            }
        }
        let (b, _, t, d) = src.shape().dims4()?;
        if d % 2 != 0 {
            crate::bail!("rope_i requires an even head dimension")
        }
        let stride = |l: &Layout| -> Result<u32> {
            match *l.dims() {
                [rows, w] if rows >= t && w == d / 2 => Ok(0),
                [batch, rows, w] if batch == b && rows >= t && w == d / 2 => {
                    match rows.checked_mul(w).and_then(|n| u32::try_from(n).ok()) {
                        Some(s) => Ok(s),
                        None => crate::bail!("rope_i batch stride exceeds u32"),
                    }
                }
                _ => crate::bail!("rope_i expected [t,d/2] or [b,t,d/2] position tables"),
            }
        };
        let (cs, ss) = (stride(cos)?, stride(sin)?);
        let count = src.shape().elem_count();
        if count == 0 {
            return Ok(Self {
                params: [0; 8],
                grid: (0, 0, 0),
                count,
            });
        }
        let pairs = (count / 2) as u32;
        let params = [
            pairs,
            (t * (d / 2)) as u32,
            (count / 2 / b) as u32,
            src.start_offset() as u32,
            cos.start_offset() as u32,
            sin.start_offset() as u32,
            cs,
            ss,
        ];
        // A Vulkan device need only support 65535 groups per axis. The DSL
        // maps both X and Y into a linear pair index with a final bounds check.
        let groups = pairs.div_ceil(64);
        // Choose the minimum row count first, then balance the row widths.
        // Just over one full row, fixing X at 65535 nearly doubles the work.
        let gy = groups.div_ceil(65_535);
        let gx = groups.div_ceil(gy);
        Ok(Self {
            params,
            grid: (gx, gy, 1),
            count,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn independent_batched_strides_and_start_offsets() -> Result<()> {
        let x = Layout::contiguous_with_offset((2, 3, 5, 10), 150);
        let c = Layout::contiguous_with_offset((2, 6, 5), 60);
        let s = Layout::contiguous_with_offset((8, 5), 40);
        let p = RopePlan::new(&x, &c, &s, [450, 120, 80])?;
        assert_eq!(p.params, [150, 25, 75, 150, 60, 40, 30, 0]);
        assert_eq!(p.grid, (3, 1, 1));
        assert_eq!(p.count, 300);
        assert!(RopePlan::new(&x, &c, &s, [450, 119, 80]).is_err());
        assert!(RopePlan::new(&x, &c, &s, [449, 120, 80]).is_err());
        Ok(())
    }
    #[test]
    fn long_prompts_split_at_exact_grid_boundary() -> Result<()> {
        for (t, expected) in [
            (65_535usize, (65_535, 1, 1)),
            (65_536, (32_768, 2, 1)),
            (65_537, (32_769, 2, 1)),
            (262_144, (52_429, 5, 1)),
            (1_048_576, (61_681, 17, 1)),
        ] {
            let x = Layout::contiguous((1, 1, t, 128));
            let cs = Layout::contiguous((t, 64));
            let p = RopePlan::new(&x, &cs, &cs, [t * 128, t * 64, t * 64])?;
            assert_eq!(p.grid, expected);
            assert_eq!(p.params[0] as usize, t * 64);
            let last = p.params[0] - 1;
            let (gx, gy, _) = p.grid;
            let row = last / (gx * 64);
            let col = last % (gx * 64);
            assert!(row < gy);
            assert_eq!(row * gx * 64 + col, last);
        }
        Ok(())
    }
    #[test]
    fn all_grid_row_boundaries_cover_every_pair_without_wraparound() -> Result<()> {
        // Exercise all changes in Y for the 32-bit ABI. Layouts only,
        // including the largest even input. Never allocate the tensors.
        let max_pairs = (u32::MAX / 2) as usize;
        for count in (0..=max_pairs).step_by(64 * 65_535).chain([max_pairs]) {
            for pairs in [count.saturating_sub(1), count, count + 1] {
                if pairs == 0 || pairs > max_pairs {
                    continue;
                }
                let x = Layout::contiguous((1, 1, pairs, 2));
                let cs = Layout::contiguous((pairs, 1));
                let p = RopePlan::new(&x, &cs, &cs, [2 * pairs, pairs, pairs])?;
                let (gx, gy, z) = p.grid;
                assert_eq!(z, 1);
                assert!((1..=65_535).contains(&gx) && (1..=65_535).contains(&gy));
                let groups = pairs.div_ceil(64);
                let launched = gx as usize * gy as usize;
                assert!(launched >= groups && launched - groups < gy as usize);
                assert!(u32::try_from(launched * 64).is_ok());
            }
        }
        Ok(())
    }

    #[test]
    fn rejects_wraparound_and_wrong_table_shapes() {
        let x = Layout::contiguous((2, 1, 3, 8));
        let good = Layout::contiguous((3, 4));
        for bad in [
            Layout::contiguous((3, 3)),
            Layout::contiguous((3, 3, 4)),
            Layout::contiguous((2, 4)),
            Layout::contiguous_with_offset((3, 4), u32::MAX as usize),
        ] {
            assert!(RopePlan::new(&x, &good, &bad, [usize::MAX; 3]).is_err());
        }
    }
}
