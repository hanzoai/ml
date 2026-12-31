use hanzo_ml::quantized::{
    moe_down_weighted_combine, moe_down_weighted_combine_with_dispatch, moe_gate_up_silu,
    moe_gate_up_silu_with_dispatch, GgmlDType, MoeDispatch, QMatMul, QTensor,
};
use hanzo_ml::{DType, Device, Result, Tensor};

#[test]
fn cpu_never_counts_a_fused_cuda_kernel() -> Result<()> {
    let dev = &Device::Cpu;
    let w = Tensor::ones((2, 32, 32), DType::F32, dev)?;
    let bank = QMatMul::from_arc(std::sync::Arc::new(QTensor::quantize(&w, GgmlDType::Q8_0)?))?;
    for batch in [1, 16, 17] {
        let x = Tensor::ones((batch, 1, 32), DType::F32, dev)?;
        let ids = Tensor::zeros((batch, 1), DType::U32, dev)?;
        let weights = Tensor::ones((batch, 1), DType::F32, dev)?;
        let (act, path) = moe_gate_up_silu_with_dispatch(&x, &ids, &bank, &bank)?;
        assert_eq!(path, MoeDispatch::Fallback);
        let original = moe_gate_up_silu(&x, &ids, &bank, &bank)?;
        assert_eq!(act.to_vec3::<f32>()?, original.to_vec3::<f32>()?);
        let (output, path) = moe_down_weighted_combine_with_dispatch(&act, &ids, &weights, &bank)?;
        assert_eq!(path, MoeDispatch::Fallback);
        let original = moe_down_weighted_combine(&act, &ids, &weights, &bank)?;
        assert_eq!(output.to_vec2::<f32>()?, original.to_vec2::<f32>()?);
    }
    Ok(())
}
