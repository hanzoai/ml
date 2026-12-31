use hanzo_ml::{DType, Device, Result, Tensor};
use hanzo_onnx::onnx::attribute_proto::AttributeType;
use hanzo_onnx::onnx::tensor_proto::DataType;
use hanzo_onnx::onnx::{
    AttributeProto, GraphProto, ModelProto, NodeProto, OperatorSetIdProto, TensorProto,
    ValueInfoProto,
};
use hanzo_onnx::quantized::{ONNX_DTYPE_INT4, ONNX_DTYPE_INT8, ONNX_DTYPE_UINT4};
use hanzo_onnx::simple_eval;
use std::collections::HashMap;

fn model_with_graph(graph: GraphProto) -> ModelProto {
    ModelProto {
        ir_version: 9,
        opset_import: vec![
            OperatorSetIdProto {
                domain: "".into(),
                version: 21,
            },
            OperatorSetIdProto {
                domain: "com.microsoft".into(),
                version: 1,
            },
        ],
        producer_name: "hanzo-onnx-test".into(),
        graph: Some(graph),
        ..Default::default()
    }
}

fn int_attr(name: &str, i: i64) -> AttributeProto {
    AttributeProto {
        name: name.into(),
        r#type: AttributeType::Int as i32,
        i,
        ..Default::default()
    }
}

fn ints_attr(name: &str, ints: Vec<i64>) -> AttributeProto {
    AttributeProto {
        name: name.into(),
        r#type: AttributeType::Ints as i32,
        ints,
        ..Default::default()
    }
}

fn f32_to_f16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let mant = b & 0x7f_ffff;
    if exp == 0 {
        return sign;
    }
    if exp == 0xff {
        return sign | 0x7c00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let hexp = exp - 127 + 15;
    if hexp >= 31 {
        return sign | 0x7c00;
    }
    if hexp <= 0 {
        return sign;
    }
    sign | ((hexp as u16) << 10) | ((mant >> 13) as u16)
}

#[test]
fn test_cast_int64_to_cumsum_large_indices_and_modes() -> Result<()> {
    // Models the Tiny-Voca speech pattern where a large F64/I32 token offset tensor is
    // Cast to INT64 and fed into CumSum (plus negative axis & exclusive/reverse coverage).
    let base: i64 = 5_000_000_000; // > u32::MAX; must not truncate to 32-bit
    let x = Tensor::from_vec(
        vec![base as f64, 1.0, 2.0, 3.0, (base + 10) as f64, -4.0],
        (2, 3),
        &Device::Cpu,
    )?;
    let axis_neg = Tensor::from_vec(vec![-1i32], (), &Device::Cpu)?;

    let graph = GraphProto {
        node: vec![
            NodeProto {
                op_type: "Cast".into(),
                input: vec!["x".into()],
                output: vec!["x_i64".into()],
                attribute: vec![int_attr("to", DataType::Int64 as i64)],
                ..Default::default()
            },
            NodeProto {
                op_type: "CumSum".into(),
                input: vec!["x_i64".into(), "axis".into()],
                output: vec!["inc".into()],
                ..Default::default()
            },
            NodeProto {
                op_type: "CumSum".into(),
                input: vec!["x_i64".into(), "axis".into()],
                output: vec!["exc_rev".into()],
                attribute: vec![int_attr("exclusive", 1), int_attr("reverse", 1)],
                ..Default::default()
            },
        ],
        output: vec![
            ValueInfoProto {
                name: "inc".into(),
                ..Default::default()
            },
            ValueInfoProto {
                name: "exc_rev".into(),
                ..Default::default()
            },
        ],
        ..Default::default()
    };

    let inputs = HashMap::from([("x".into(), x), ("axis".into(), axis_neg)]);
    let out = simple_eval(&model_with_graph(graph), inputs)?;

    let inc = out["inc"].tensor()?;
    assert_eq!(inc.dtype(), DType::I64);
    assert_eq!(
        inc.to_vec2::<i64>()?,
        vec![vec![base, base + 1, base + 3], vec![3, base + 13, base + 9],]
    );

    let exc_rev = out["exc_rev"].tensor()?;
    assert_eq!(exc_rev.dtype(), DType::I64);
    assert_eq!(
        exc_rev.to_vec2::<i64>()?,
        vec![vec![3, 2, 0], vec![base + 6, -4, 0],]
    );
    Ok(())
}

#[test]
fn test_reduce_and_gather_int32_int64_handling() -> Result<()> {
    let x_i32 = Tensor::from_vec(vec![10i32, 20, 30, 40, 50, 60], (2, 3), &Device::Cpu)?;
    let axes_neg = Tensor::from_vec(vec![-1i32], (1,), &Device::Cpu)?;
    let gather_idx = Tensor::from_vec(vec![-1i32, 0], (1, 2), &Device::Cpu)?;

    let graph = GraphProto {
        node: vec![
            NodeProto {
                op_type: "ReduceSum".into(),
                input: vec!["x".into(), "axes".into()],
                output: vec!["rsum".into()],
                attribute: vec![int_attr("keepdims", 0)],
                ..Default::default()
            },
            NodeProto {
                op_type: "ReduceMean".into(),
                input: vec!["x".into(), "axes".into()],
                output: vec!["rmean".into()],
                attribute: vec![int_attr("keepdims", 0)],
                ..Default::default()
            },
            NodeProto {
                op_type: "ReduceMax".into(),
                input: vec!["x".into(), "axes".into()],
                output: vec!["rmax".into()],
                attribute: vec![int_attr("keepdims", 1)],
                ..Default::default()
            },
            NodeProto {
                op_type: "ReduceMin".into(),
                input: vec!["x".into(), "axes".into()],
                output: vec!["rmin".into()],
                attribute: vec![int_attr("keepdims", 1)],
                ..Default::default()
            },
            NodeProto {
                op_type: "Gather".into(),
                input: vec!["x".into(), "gidx".into()],
                output: vec!["gathered".into()],
                attribute: vec![int_attr("axis", 1)],
                ..Default::default()
            },
        ],
        output: vec![
            ValueInfoProto {
                name: "rsum".into(),
                ..Default::default()
            },
            ValueInfoProto {
                name: "rmean".into(),
                ..Default::default()
            },
            ValueInfoProto {
                name: "rmax".into(),
                ..Default::default()
            },
            ValueInfoProto {
                name: "rmin".into(),
                ..Default::default()
            },
            ValueInfoProto {
                name: "gathered".into(),
                ..Default::default()
            },
        ],
        ..Default::default()
    };

    let inputs = HashMap::from([
        ("x".into(), x_i32),
        ("axes".into(), axes_neg),
        ("gidx".into(), gather_idx),
    ]);
    let out = simple_eval(&model_with_graph(graph), inputs)?;

    assert_eq!(out["rsum"].tensor()?.to_vec1::<i32>()?, vec![60, 150]);
    assert_eq!(out["rmean"].tensor()?.to_vec1::<i32>()?, vec![20, 50]);
    assert_eq!(
        out["rmax"].tensor()?.to_vec2::<i32>()?,
        vec![vec![30], vec![60]]
    );
    assert_eq!(
        out["rmin"].tensor()?.to_vec2::<i32>()?,
        vec![vec![10], vec![40]]
    );
    assert_eq!(
        out["gathered"].tensor()?.to_vec3::<i32>()?,
        vec![vec![vec![30, 10]], vec![vec![60, 40]]]
    );
    Ok(())
}

#[test]
fn test_gather_block_quantized_uint4_and_int8_with_zero_points() -> Result<()> {
    // Part A: Cohere Transcribe Q4F16 style — native UINT4 initializer `[3, 4]` with block_size=2,
    // packed UINT4 zero_points `[3, 2]`, F16 scales `[3, 2]`, negative/2D indices.
    // Row 0 nibbles: [2, 10 | 4, 12] (bytes [0xA2, 0xC4])
    // Row 1 nibbles: [1, 3  | 8, 9 ] (bytes [0x31, 0x98])
    // Row 2 nibbles: [15, 7 | 0, 5 ] (bytes [0x7F, 0x50])
    let data_bytes_u4 = vec![0xA2u8, 0xC4, 0x31, 0x98, 0x7F, 0x50];
    // zero_points `[3, 2]` UINT4 -> 6 nibbles:
    // Row 0: [2, 4] (0x42), Row 1: [1, 8] (0x81), Row 2: [7, 0] (0x07)
    let zp_bytes_u4 = vec![0x42u8, 0x81, 0x07];
    let scales_f16: Vec<u16> = [0.5f32, 2.0, 1.0, 0.25, 0.5, 4.0]
        .iter()
        .map(|&v| f32_to_f16_bits(v))
        .collect();
    let scales_raw_f16: Vec<u8> = scales_f16.iter().flat_map(|b| b.to_le_bytes()).collect();

    // Part B: Chatterbox-Nano INT8 initializer `[3, 4]`, block_size=2, INT8 zero_points `[3, 2]`, F32 scales
    let data_i8: Vec<u8> = [-2i8, 6, -4, 4, 10, -10, 0, 8, -1, 3, 5, -3]
        .iter()
        .map(|&v| v as u8)
        .collect();
    let zp_i8: Vec<u8> = [-2i8, 0, 2, 4, -1, 1].iter().map(|&v| v as u8).collect();

    let graph = GraphProto {
        initializer: vec![
            TensorProto {
                name: "w_u4".into(),
                data_type: ONNX_DTYPE_UINT4,
                dims: vec![3, 4],
                raw_data: data_bytes_u4,
                ..Default::default()
            },
            TensorProto {
                name: "zp_u4".into(),
                data_type: ONNX_DTYPE_UINT4,
                dims: vec![3, 2],
                raw_data: zp_bytes_u4,
                ..Default::default()
            },
            TensorProto {
                name: "s_f16".into(),
                data_type: DataType::Float16 as i32,
                dims: vec![3, 2],
                raw_data: scales_raw_f16,
                ..Default::default()
            },
            TensorProto {
                name: "w_i8".into(),
                data_type: ONNX_DTYPE_INT8,
                dims: vec![3, 4],
                raw_data: data_i8,
                ..Default::default()
            },
            TensorProto {
                name: "zp_i8".into(),
                data_type: ONNX_DTYPE_INT8,
                dims: vec![3, 2],
                raw_data: zp_i8,
                ..Default::default()
            },
            TensorProto {
                name: "s_f32".into(),
                data_type: DataType::Float as i32,
                dims: vec![3, 2],
                float_data: vec![0.5, 2.0, 1.0, 0.25, 4.0, 0.5],
                ..Default::default()
            },
        ],
        node: vec![
            NodeProto {
                domain: "com.microsoft".into(),
                op_type: "GatherBlockQuantized".into(),
                input: vec!["w_u4".into(), "idx".into(), "s_f16".into(), "zp_u4".into()],
                output: vec!["out_u4".into()],
                attribute: vec![
                    int_attr("gather_axis", 0),
                    int_attr("quantize_axis", 1),
                    int_attr("block_size", 2),
                    int_attr("bits", 4),
                ],
                ..Default::default()
            },
            NodeProto {
                domain: "com.microsoft".into(),
                op_type: "GatherBlockQuantized".into(),
                input: vec!["w_i8".into(), "idx".into(), "s_f32".into(), "zp_i8".into()],
                output: vec!["out_i8".into()],
                attribute: vec![
                    int_attr("gather_axis", 0),
                    int_attr("quantize_axis", 1),
                    int_attr("block_size", 2),
                    int_attr("bits", 8),
                ],
                ..Default::default()
            },
        ],
        output: vec![
            ValueInfoProto {
                name: "out_u4".into(),
                ..Default::default()
            },
            ValueInfoProto {
                name: "out_i8".into(),
                ..Default::default()
            },
        ],
        ..Default::default()
    };

    // idx [-1, 0] -> row 2, row 0
    let idx = Tensor::from_vec(vec![-1i64, 0], (1, 2), &Device::Cpu)?;
    let out = simple_eval(
        &model_with_graph(graph),
        HashMap::from([("idx".into(), idx)]),
    )?;

    let out_u4 = out["out_u4"].tensor()?;
    assert_eq!(out_u4.dtype(), DType::F16);
    assert_eq!(out_u4.dims(), &[1, 2, 4]);
    let got_u4 = out_u4.to_dtype(DType::F32)?.to_vec3::<f32>()?;
    // Row 2: blk0 (zp=7,s=0.5): [(15-7)*0.5=4.0, (7-7)*0.5=0.0]; blk1 (zp=0,s=4.0): [0.0, 20.0]
    // Row 0: blk0 (zp=2,s=0.5): [(2-2)*0.5=0.0, (10-2)*0.5=4.0]; blk1 (zp=4,s=2.0): [(4-4)*2=0.0, (12-4)*2=16.0]
    assert_eq!(
        got_u4,
        vec![vec![vec![4.0, 0.0, 0.0, 20.0], vec![0.0, 4.0, 0.0, 16.0]]]
    );

    let out_i8 = out["out_i8"].tensor()?;
    assert_eq!(out_i8.dtype(), DType::F32);
    assert_eq!(out_i8.dims(), &[1, 2, 4]);
    // Row 2: blk0 (zp=-1,s=4): [(-1 - -1)*4=0, (3 - -1)*4=16]; blk1 (zp=1,s=0.5): [(5-1)*0.5=2, (-3-1)*0.5=-2]
    // Row 0: blk0 (zp=-2,s=0.5): [(-2 - -2)*0.5=0, (6 - -2)*0.5=4]; blk1 (zp=0,s=2): [-8, 8]
    assert_eq!(
        out_i8.to_vec3::<f32>()?,
        vec![vec![vec![0.0, 16.0, 2.0, -2.0], vec![0.0, 4.0, -8.0, 8.0]]]
    );
    Ok(())
}

#[test]
fn test_gather_block_quantized_u8_packed_int4_and_matmul_nbits_and_dequant() -> Result<()> {
    // Packed U8 4-bit container `[3, 2]` (logical `[3, 4]`, block_size=4) + INT4 DequantizeLinear + MatMulNBits
    let packed_u8 = Tensor::from_vec(
        vec![0xA8u8, 0x97, 0x88, 0x88, 0x08, 0x8F],
        (3, 2),
        &Device::Cpu,
    )?;
    let scales_u8 = Tensor::from_vec(vec![0.5f32, 1.0, 2.0], (3, 1), &Device::Cpu)?;
    let idx = Tensor::from_vec(vec![2i32, 0], (2,), &Device::Cpu)?;

    // MatMulNBits: K=4, N=2, bits=4, block_size=4 -> B [2, 1, 2], default zp = 8
    // Row 0 nibbles: [8, 9, 8, 10] -> q-8 = [0, 1, 0, 2], scale=0.5 -> [0, 0.5, 0, 1.0]
    // Row 1 nibbles: [6, 8, 12, 8] -> q-8 = [-2, 0, 4, 0], scale=1.0 -> [-2, 0, 4, 0]
    let a = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (1, 4), &Device::Cpu)?;
    let b = Tensor::from_vec(vec![0x98u8, 0xA8, 0x86, 0x8C], (2, 1, 2), &Device::Cpu)?;
    let mm_scales = Tensor::from_vec(vec![0.5f32, 1.0], (2, 1), &Device::Cpu)?;
    let bias = Tensor::from_vec(vec![10.0f32, -5.0], (2,), &Device::Cpu)?;

    let graph = GraphProto {
        initializer: vec![
            TensorProto {
                name: "dq_x".into(),
                data_type: ONNX_DTYPE_INT4,
                dims: vec![2, 2],
                int32_data: vec![-8, 7, 1, -2],
                ..Default::default()
            },
            TensorProto {
                name: "dq_s".into(),
                data_type: DataType::Float as i32,
                dims: vec![2],
                float_data: vec![0.5, 2.0],
                ..Default::default()
            },
        ],
        node: vec![
            NodeProto {
                domain: "com.microsoft".into(),
                op_type: "GatherBlockQuantized".into(),
                input: vec!["packed".into(), "idx".into(), "scales_u8".into()],
                output: vec!["gbq_u8".into()],
                attribute: vec![
                    int_attr("gather_axis", 0),
                    int_attr("quantize_axis", 1),
                    int_attr("block_size", 4),
                    int_attr("bits", 4),
                ],
                ..Default::default()
            },
            NodeProto {
                domain: "com.microsoft".into(),
                op_type: "MatMulNBits".into(),
                input: vec![
                    "a".into(),
                    "b".into(),
                    "mm_scales".into(),
                    "".into(),
                    "".into(),
                    "bias".into(),
                ],
                output: vec!["mm_out".into()],
                attribute: vec![
                    int_attr("K", 4),
                    int_attr("N", 2),
                    int_attr("bits", 4),
                    int_attr("block_size", 4),
                ],
                ..Default::default()
            },
            NodeProto {
                op_type: "DequantizeLinear".into(),
                input: vec!["dq_x".into(), "dq_s".into()],
                output: vec!["dq_out".into()],
                attribute: vec![int_attr("axis", 0)],
                ..Default::default()
            },
        ],
        output: vec![
            ValueInfoProto {
                name: "gbq_u8".into(),
                ..Default::default()
            },
            ValueInfoProto {
                name: "mm_out".into(),
                ..Default::default()
            },
            ValueInfoProto {
                name: "dq_out".into(),
                ..Default::default()
            },
        ],
        ..Default::default()
    };

    let inputs = HashMap::from([
        ("packed".into(), packed_u8),
        ("scales_u8".into(), scales_u8),
        ("idx".into(), idx),
        ("a".into(), a),
        ("b".into(), b),
        ("mm_scales".into(), mm_scales),
        ("bias".into(), bias),
    ]);
    let out = simple_eval(&model_with_graph(graph), inputs)?;

    // Row 2 bytes [0x08, 0x8F] -> [8, 0, 15, 8] * 2.0 = [16, 0, 30, 16]
    // Row 0 bytes [0xA8, 0x97] -> [8, 10, 7, 9] * 0.5 = [4, 5, 3.5, 4.5]
    assert_eq!(
        out["gbq_u8"].tensor()?.to_vec2::<f32>()?,
        vec![vec![16.0, 0.0, 30.0, 16.0], vec![4.0, 5.0, 3.5, 4.5]]
    );
    // mm_out:
    // col0 = 1*0 + 2*0.5 + 3*0 + 4*1.0 + 10 = 15.0
    // col1 = 1*(-2) + 2*0 + 3*4 + 4*0 - 5 = 5.0
    assert_eq!(
        out["mm_out"].tensor()?.to_vec2::<f32>()?,
        vec![vec![15.0, 5.0]]
    );
    // dq_out: row0 * 0.5 = [-4.0, 3.5], row1 * 2.0 = [2.0, -4.0]
    assert_eq!(
        out["dq_out"].tensor()?.to_vec2::<f32>()?,
        vec![vec![-4.0, 3.5], vec![2.0, -4.0]]
    );

    // Silence unused helper warning cleanly by exercising `ints_attr` in ReduceSum opset-11 style check.
    let _ = ints_attr("axes", vec![-1]);
    Ok(())
}

#[test]
fn test_sota_speech_extended_ops_and_external_data() -> Result<()> {
    use hanzo_onnx::onnx::StringStringEntryProto;
    use hanzo_onnx::read_file;
    use std::io::Write;

    let tmp_dir = std::env::temp_dir().join(format!(
        "hanzo_onnx_ext_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&tmp_dir)?;
    let data_bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut df = std::fs::File::create(tmp_dir.join("weights.onnx_data"))?;
    df.write_all(&data_bytes)?;
    drop(df);

    // Test external_data loading + LayerNormalization + ConvTranspose 1D + AveragePool 1D ceil_mode + STFT + MultiHeadAttention + Mod + NonZero + ReduceProd + Elu + Softplus + IsNaN + Round + Reciprocal + Resize 1D + Pad constant(3 inputs)
    let ext_init = TensorProto {
        name: "ext_scale".into(),
        data_type: DataType::Float as i32,
        dims: vec![4],
        data_location: 1, // EXTERNAL
        external_data: vec![
            StringStringEntryProto {
                key: "location".into(),
                value: "weights.onnx_data".into(),
            },
            StringStringEntryProto {
                key: "offset".into(),
                value: "0".into(),
            },
            StringStringEntryProto {
                key: "length".into(),
                value: "16".into(),
            },
        ],
        ..Default::default()
    };

    let model = model_with_graph(GraphProto {
        initializer: vec![
            ext_init,
            TensorProto {
                name: "ln_bias".into(),
                data_type: DataType::Float as i32,
                dims: vec![4],
                float_data: vec![0.5, 0.5, 0.5, 0.5],
                ..Default::default()
            },
            TensorProto {
                name: "ct_w".into(),
                data_type: DataType::Float as i32,
                dims: vec![1, 1, 2],
                float_data: vec![1.0, 2.0],
                ..Default::default()
            },
            TensorProto {
                name: "mod_div".into(),
                data_type: DataType::Int64 as i32,
                dims: vec![3],
                int64_data: vec![3, 3, 3],
                ..Default::default()
            },
            TensorProto {
                name: "mod_in".into(),
                data_type: DataType::Int64 as i32,
                dims: vec![3],
                int64_data: vec![-1, 4, 7],
                ..Default::default()
            },
            TensorProto {
                name: "pads_1d".into(),
                data_type: DataType::Int64 as i32,
                dims: vec![6],
                int64_data: vec![0, 0, 1, 0, 0, 1],
                ..Default::default()
            },
            TensorProto {
                name: "pad_val".into(),
                data_type: DataType::Float as i32,
                dims: vec![],
                float_data: vec![9.0],
                ..Default::default()
            },
            TensorProto {
                name: "stft_step".into(),
                data_type: DataType::Int64 as i32,
                dims: vec![],
                int64_data: vec![2],
                ..Default::default()
            },
            TensorProto {
                name: "stft_len".into(),
                data_type: DataType::Int64 as i32,
                dims: vec![],
                int64_data: vec![4],
                ..Default::default()
            },
            TensorProto {
                name: "resize_sizes".into(),
                data_type: DataType::Int64 as i32,
                dims: vec![3],
                int64_data: vec![1, 1, 4],
                ..Default::default()
            },
        ],
        node: vec![
            NodeProto {
                op_type: "LayerNormalization".into(),
                input: vec!["x".into(), "ext_scale".into(), "ln_bias".into()],
                output: vec!["ln_out".into()],
                attribute: vec![int_attr("axis", -1)],
                ..Default::default()
            },
            NodeProto {
                op_type: "ConvTranspose".into(),
                input: vec!["c_in".into(), "ct_w".into()],
                output: vec!["ct_out".into()],
                attribute: vec![ints_attr("strides", vec![2]), ints_attr("pads", vec![0, 0])],
                ..Default::default()
            },
            NodeProto {
                op_type: "AveragePool".into(),
                input: vec!["pool_in".into()],
                output: vec!["pool_out".into()],
                attribute: vec![
                    ints_attr("kernel_shape", vec![2]),
                    ints_attr("strides", vec![2]),
                    int_attr("ceil_mode", 1),
                    int_attr("count_include_pad", 1),
                ],
                ..Default::default()
            },
            NodeProto {
                op_type: "Mod".into(),
                input: vec!["mod_in".into(), "mod_div".into()],
                output: vec!["mod_out".into()],
                ..Default::default()
            },
            NodeProto {
                op_type: "Pad".into(),
                input: vec!["c_in".into(), "pads_1d".into(), "pad_val".into()],
                output: vec!["pad_out".into()],
                ..Default::default()
            },
            NodeProto {
                op_type: "Resize".into(),
                input: vec!["c_in".into(), "".into(), "".into(), "resize_sizes".into()],
                output: vec!["resize_out".into()],
                ..Default::default()
            },
            NodeProto {
                op_type: "STFT".into(),
                input: vec![
                    "sig".into(),
                    "stft_step".into(),
                    "".into(),
                    "stft_len".into(),
                ],
                output: vec!["stft_out".into()],
                attribute: vec![int_attr("onesided", 1)],
                ..Default::default()
            },
            NodeProto {
                domain: "com.microsoft".into(),
                op_type: "MultiHeadAttention".into(),
                input: vec!["qkv".into(), "qkv".into(), "qkv".into()],
                output: vec!["mha_out".into()],
                attribute: vec![int_attr("num_heads", 2)],
                ..Default::default()
            },
            NodeProto {
                op_type: "NonZero".into(),
                input: vec!["nz_in".into()],
                output: vec!["nz_out".into()],
                ..Default::default()
            },
            NodeProto {
                op_type: "ReduceProd".into(),
                input: vec!["nz_in".into()],
                output: vec!["rprod_out".into()],
                attribute: vec![int_attr("keepdims", 0)],
                ..Default::default()
            },
            NodeProto {
                op_type: "Softplus".into(),
                input: vec!["c_in".into()],
                output: vec!["sp_out".into()],
                ..Default::default()
            },
            NodeProto {
                op_type: "Elu".into(),
                input: vec!["c_in".into()],
                output: vec!["elu_out".into()],
                ..Default::default()
            },
            NodeProto {
                op_type: "Round".into(),
                input: vec!["c_in".into()],
                output: vec!["round_out".into()],
                ..Default::default()
            },
            NodeProto {
                op_type: "Reciprocal".into(),
                input: vec!["c_in".into()],
                output: vec!["recip_out".into()],
                ..Default::default()
            },
            NodeProto {
                op_type: "IsNaN".into(),
                input: vec!["nan_in".into()],
                output: vec!["nan_out".into()],
                ..Default::default()
            },
        ],
        output: vec![
            ValueInfoProto {
                name: "ln_out".into(),
                ..Default::default()
            },
            ValueInfoProto {
                name: "ct_out".into(),
                ..Default::default()
            },
            ValueInfoProto {
                name: "pool_out".into(),
                ..Default::default()
            },
            ValueInfoProto {
                name: "mod_out".into(),
                ..Default::default()
            },
            ValueInfoProto {
                name: "pad_out".into(),
                ..Default::default()
            },
            ValueInfoProto {
                name: "resize_out".into(),
                ..Default::default()
            },
            ValueInfoProto {
                name: "stft_out".into(),
                ..Default::default()
            },
            ValueInfoProto {
                name: "mha_out".into(),
                ..Default::default()
            },
            ValueInfoProto {
                name: "nz_out".into(),
                ..Default::default()
            },
            ValueInfoProto {
                name: "rprod_out".into(),
                ..Default::default()
            },
            ValueInfoProto {
                name: "sp_out".into(),
                ..Default::default()
            },
            ValueInfoProto {
                name: "elu_out".into(),
                ..Default::default()
            },
            ValueInfoProto {
                name: "round_out".into(),
                ..Default::default()
            },
            ValueInfoProto {
                name: "recip_out".into(),
                ..Default::default()
            },
            ValueInfoProto {
                name: "nan_out".into(),
                ..Default::default()
            },
        ],
        ..Default::default()
    });

    use prost::Message;
    let model_path = tmp_dir.join("test_ext.onnx");
    std::fs::write(&model_path, model.encode_to_vec())?;
    let loaded = read_file(&model_path)?;
    std::fs::remove_dir_all(&tmp_dir)?;

    let out = simple_eval(
        &loaded,
        HashMap::from([
            (
                "x".into(),
                Tensor::from_vec(vec![0.0f32, 1.0, 2.0, 3.0], (1, 4), &Device::Cpu)?,
            ),
            (
                "c_in".into(),
                Tensor::from_vec(vec![1.0f32, 2.0], (1, 1, 2), &Device::Cpu)?,
            ),
            (
                "pool_in".into(),
                Tensor::from_vec(vec![2.0f32, 4.0, 6.0], (1, 1, 3), &Device::Cpu)?,
            ),
            (
                "sig".into(),
                Tensor::from_vec(vec![1.0f32, 0.0, -1.0, 0.0], (1, 4), &Device::Cpu)?,
            ),
            (
                "qkv".into(),
                Tensor::from_vec(vec![1.0f32, 0.0, 0.0, 1.0], (1, 1, 4), &Device::Cpu)?,
            ),
            (
                "nz_in".into(),
                Tensor::from_vec(vec![0i64, 2, 0, 3], (2, 2), &Device::Cpu)?,
            ),
            (
                "nan_in".into(),
                Tensor::from_vec(vec![1.0f32, f32::NAN], (2,), &Device::Cpu)?,
            ),
        ]),
    )?;

    assert_eq!(
        out["ct_out"].tensor()?.to_vec3::<f32>()?,
        vec![vec![vec![1.0, 2.0, 2.0, 4.0]]]
    );
    assert_eq!(
        out["pool_out"].tensor()?.to_vec3::<f32>()?,
        vec![vec![vec![3.0, 3.0]]]
    );
    assert_eq!(out["mod_out"].tensor()?.to_vec1::<i64>()?, vec![2, 1, 1]);
    assert_eq!(
        out["pad_out"].tensor()?.to_vec3::<f32>()?,
        vec![vec![vec![9.0, 1.0, 2.0, 9.0]]]
    );
    assert_eq!(
        out["resize_out"].tensor()?.to_vec3::<f32>()?,
        vec![vec![vec![1.0, 1.0, 2.0, 2.0]]]
    );
    assert_eq!(out["stft_out"].tensor()?.dims(), &[1, 1, 3, 2]);
    // DFT of [1, 0, -1, 0]: bin 0 = 0+0i, bin 1 = 2+0i, bin 2 = 0+0i
    let stft_v = out["stft_out"].tensor()?.flatten_all()?.to_vec1::<f32>()?;
    assert!((stft_v[2] - 2.0).abs() < 1e-5);
    assert_eq!(out["mha_out"].tensor()?.dims(), &[1, 1, 4]);
    assert_eq!(
        out["nz_out"].tensor()?.to_vec2::<i64>()?,
        vec![vec![0, 1], vec![1, 1]]
    );
    assert_eq!(out["rprod_out"].tensor()?.to_vec0::<i64>()?, 0);
    assert_eq!(
        out["round_out"].tensor()?.to_vec3::<f32>()?,
        vec![vec![vec![1.0, 2.0]]]
    );
    assert_eq!(
        out["recip_out"].tensor()?.to_vec3::<f32>()?,
        vec![vec![vec![1.0, 0.5]]]
    );
    assert_eq!(out["nan_out"].tensor()?.to_vec1::<u8>()?, vec![0, 1]);
    assert_eq!(out["sp_out"].tensor()?.dims(), &[1, 1, 2]);
    assert_eq!(out["elu_out"].tensor()?.dims(), &[1, 1, 2]);
    assert_eq!(out["ln_out"].tensor()?.dims(), &[1, 4]);
    Ok(())
}
