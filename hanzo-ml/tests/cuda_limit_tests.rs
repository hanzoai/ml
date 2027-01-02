use hanzo_ml::cuda::{check_elem_count, check_shape_elem_count, MAX_CUDA_ELEMENTS};
use hanzo_ml::{Result, Shape};

#[test]
fn test_cuda_max_element_limit() -> Result<()> {
    assert_eq!(MAX_CUDA_ELEMENTS, 1usize << 40);
    assert!(MAX_CUDA_ELEMENTS > i32::MAX as usize);

    // Boundary conditions:
    // Exactly at the boundary: must succeed.
    assert!(check_elem_count(MAX_CUDA_ELEMENTS).is_ok());

    // Below the boundary (including > 2^31 tensors like PLE tables & batched lm_head): must succeed.
    assert!(check_elem_count(0).is_ok());
    assert!(check_elem_count(1024).is_ok());
    assert!(check_elem_count(2_709_520_384).is_ok());
    assert!(check_elem_count(3_221_225_472).is_ok());
    assert!(check_elem_count(6_610_223_104).is_ok());
    assert!(check_elem_count(MAX_CUDA_ELEMENTS - 1).is_ok());

    // One past the 64-bit safety boundary: must be refused.
    assert!(check_elem_count(MAX_CUDA_ELEMENTS + 1).is_err());
    assert!(check_elem_count(usize::MAX).is_err());

    // 64-bit grid-stride shapes > 2^31 must succeed cleanly:
    let shape = Shape::from((16384, 16384, 12));
    assert_eq!(shape.elem_count(), 3_221_225_472);
    assert!(check_elem_count(shape.elem_count()).is_ok());
    assert_eq!(check_shape_elem_count(&shape)?, 3_221_225_472);

    Ok(())
}

#[test]
fn test_cuda_shape_checked_arithmetic_overflow() -> Result<()> {
    // Normal shape:
    let shape = Shape::from((2, 3, 4));
    assert_eq!(check_shape_elem_count(&shape)?, 24);

    // Shape that wraps to 0 in 64-bit unchecked multiplication (Codex review case):
    // (1usize << 32) * (1usize << 32) wraps to 0 modulo 2^64.
    // check_shape_elem_count uses checked multiplication so it must return Err, not Ok(0).
    let wrapping_shape = Shape::from((1usize << 32, 1usize << 32));
    assert!(check_shape_elem_count(&wrapping_shape).is_err());

    // Shape with multi-dim product exceeding usize:
    let huge_shape = Shape::from((1usize << 40, 1usize << 30));
    assert!(check_shape_elem_count(&huge_shape).is_err());

    // Shape with single dim exceeding MAX_CUDA_ELEMENTS:
    let single_huge_dim = Shape::from((MAX_CUDA_ELEMENTS + 1, 1));
    assert!(check_shape_elem_count(&single_huge_dim).is_err());

    // Shape exactly at the boundary:
    let exact_boundary = Shape::from((MAX_CUDA_ELEMENTS, 1));
    assert_eq!(check_shape_elem_count(&exact_boundary)?, MAX_CUDA_ELEMENTS);

    Ok(())
}

#[test]
fn test_cuda_device_refuses_large_tensor() -> Result<()> {
    if !hanzo_ml::utils::cuda_is_available() {
        return Ok(());
    }
    let dev = hanzo_ml::Device::new_cuda(0)?;
    let shape = Shape::from((MAX_CUDA_ELEMENTS + 1, 1));
    let res = hanzo_ml::Tensor::zeros(shape, hanzo_ml::DType::F32, &dev);
    assert!(res.is_err());
    Ok(())
}

#[test]
fn test_cuda_refuses_broadcast_to_device() -> Result<()> {
    if !hanzo_ml::utils::cuda_is_available() {
        return Ok(());
    }
    let cuda_dev = hanzo_ml::Device::new_cuda(0)?;
    // Create a 1-element tensor on CPU, then broadcast it past MAX_CUDA_ELEMENTS
    let cpu_t = hanzo_ml::Tensor::zeros((1, 1), hanzo_ml::DType::F32, &hanzo_ml::Device::Cpu)?;
    let broadcasted = cpu_t.broadcast_as((MAX_CUDA_ELEMENTS + 1, 1))?;
    // Moving this broadcasted tensor to CUDA must be refused
    let res = broadcasted.to_device(&cuda_dev);
    assert!(res.is_err());
    Ok(())
}

#[test]
fn test_cuda_refuses_broadcast_as() -> Result<()> {
    if !hanzo_ml::utils::cuda_is_available() {
        return Ok(());
    }
    let cuda_dev = hanzo_ml::Device::new_cuda(0)?;
    let cuda_t = hanzo_ml::Tensor::zeros((1, 1), hanzo_ml::DType::F32, &cuda_dev)?;
    let res = cuda_t.broadcast_as((MAX_CUDA_ELEMENTS + 1, 1));
    assert!(res.is_err());
    Ok(())
}

#[test]
fn test_cuda_refuses_reshape_overflow() -> Result<()> {
    if !hanzo_ml::utils::cuda_is_available() {
        return Ok(());
    }
    let cuda_dev = hanzo_ml::Device::new_cuda(0)?;
    let cuda_t = hanzo_ml::Tensor::zeros(0, hanzo_ml::DType::F32, &cuda_dev)?;
    let res = cuda_t.reshape((1usize << 32, 1usize << 32));
    assert!(res.is_err());
    Ok(())
}

#[test]
fn test_cuda_empty_shapes_with_large_dim() -> Result<()> {
    // Shapes containing a 0 dimension have zero elements regardless of other dimensions
    let shape_trailing_zero = Shape::from((hanzo_ml::cuda::MAX_CUDA_ELEMENTS + 1, 0));
    assert_eq!(
        hanzo_ml::cuda::check_shape_elem_count(&shape_trailing_zero)?,
        0
    );

    let shape_leading_zero = Shape::from((0, hanzo_ml::cuda::MAX_CUDA_ELEMENTS + 1));
    assert_eq!(
        hanzo_ml::cuda::check_shape_elem_count(&shape_leading_zero)?,
        0
    );

    let shape_wrapping_zero = Shape::from((1usize << 32, 0, 1usize << 32));
    assert_eq!(
        hanzo_ml::cuda::check_shape_elem_count(&shape_wrapping_zero)?,
        0
    );

    Ok(())
}
