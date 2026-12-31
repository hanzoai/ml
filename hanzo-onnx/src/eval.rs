use crate::onnx::attribute_proto::AttributeType;
use crate::onnx::tensor_proto::DataType;
use crate::onnx::{self, GraphProto};
use crate::value::Value;
use hanzo_ml::Module;
use hanzo_ml::{bail, DType, Device, IndexOp, Result, Tensor};
use hanzo_nn::activation::PReLU;
use std::collections::{HashMap, HashSet};

/// The graph's live edges: every value produced so far, under the name that names it.
///
/// A newtype over the map for ONE reason — `insert` takes anything that IS a value, so
/// an operator that produces a tensor hands over a tensor and an operator that produces
/// a table hands over a table, with no conversion written at either site. The map's
/// element type widened from `Tensor` to [`Value`] without 87 operators having to learn
/// about it.
#[derive(Debug, Default)]
struct Edges(HashMap<String, Value>);

impl Edges {
    fn insert(&mut self, name: String, value: impl Into<Value>) {
        self.0.insert(name, value.into());
    }

    fn get(&self, name: &str) -> Option<&Value> {
        self.0.get(name)
    }

    fn remove(&mut self, name: &str) -> Option<Value> {
        self.0.remove(name)
    }
}

pub fn dtype(dt: DataType) -> Option<DType> {
    match dt {
        DataType::Uint8 => Some(DType::U8),
        DataType::Int16 => Some(DType::I16),
        DataType::Uint32 => Some(DType::U32),
        DataType::Int64 => Some(DType::I64),
        DataType::Float16 => Some(DType::F16),
        DataType::Bfloat16 => Some(DType::BF16),
        DataType::Float => Some(DType::F32),
        DataType::Double => Some(DType::F64),
        DataType::Bool => Some(DType::U8),
        _ => None,
    }
}

/// Which operator domain a node names.
///
/// `op_type` is only meaningful inside a domain: `ai.onnx.ml` defines a `Cast`
/// with different semantics than the `ai.onnx` one, so a lookup keyed on
/// `op_type` alone can silently answer with the wrong operator. `NodeProto`
/// already carries the domain (`onnx.proto3`, `NodeProto.domain`); reading it
/// makes that confusion unrepresentable rather than merely unlikely.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Domain {
    /// `ai.onnx` — the neural-network operator set. Exporters spell the default
    /// domain as the empty string; `"ai.onnx"` is the same domain written out.
    Standard,
    /// `ai.onnx.ml` — the classical (non-neural) operator set: tree ensembles,
    /// linear models, and the feature transforms that feed them.
    Ml,
    /// `com.microsoft` — ONNX Runtime contrib operators (`GatherBlockQuantized`,
    /// `MatMulNBits`, etc.).
    Microsoft,
}

impl Domain {
    pub fn of(node: &onnx::NodeProto) -> Result<Self> {
        match node.domain.as_str() {
            "" | "ai.onnx" => Ok(Self::Standard),
            "ai.onnx.ml" => Ok(Self::Ml),
            "com.microsoft" => Ok(Self::Microsoft),
            other => bail!(
                "unsupported operator domain {other:?} for op_type {} in {}",
                node.op_type,
                node.name
            ),
        }
    }
}

pub(crate) trait Attr {
    const TYPE: AttributeType;
    fn get(attr: &onnx::AttributeProto) -> Result<&Self>;
}

pub(crate) trait AttrOwned: Sized {
    const TYPE: AttributeType;
    fn get(attr: &onnx::AttributeProto) -> Result<Self>;
}

impl Attr for i64 {
    const TYPE: AttributeType = AttributeType::Int;
    fn get(attr: &onnx::AttributeProto) -> Result<&Self> {
        Ok(&attr.i)
    }
}

impl Attr for f32 {
    const TYPE: AttributeType = AttributeType::Float;
    fn get(attr: &onnx::AttributeProto) -> Result<&Self> {
        Ok(&attr.f)
    }
}

impl Attr for [i64] {
    const TYPE: AttributeType = AttributeType::Ints;
    fn get(attr: &onnx::AttributeProto) -> Result<&Self> {
        Ok(attr.ints.as_slice())
    }
}

impl Attr for [f32] {
    const TYPE: AttributeType = AttributeType::Floats;
    fn get(attr: &onnx::AttributeProto) -> Result<&Self> {
        Ok(attr.floats.as_slice())
    }
}

impl Attr for str {
    const TYPE: AttributeType = AttributeType::String;
    fn get(attr: &onnx::AttributeProto) -> Result<&Self> {
        std::str::from_utf8(&attr.s).map_err(hanzo_ml::Error::wrap)
    }
}

impl Attr for GraphProto {
    const TYPE: AttributeType = AttributeType::Graph;
    fn get(attr: &onnx::AttributeProto) -> Result<&Self> {
        attr.g
            .as_ref()
            .ok_or_else(|| hanzo_ml::Error::Msg("attribute does not contain graph".to_string()))
    }
}

impl AttrOwned for Vec<String> {
    const TYPE: AttributeType = AttributeType::Strings;
    fn get(attr: &onnx::AttributeProto) -> Result<Self> {
        let mut ret = vec![];
        for bytes in attr.strings.iter() {
            let s = String::from_utf8(bytes.clone()).map_err(hanzo_ml::Error::wrap)?;
            ret.push(s);
        }
        Ok(ret)
    }
}

impl AttrOwned for Tensor {
    const TYPE: AttributeType = AttributeType::Tensor;
    fn get(attr: &onnx::AttributeProto) -> Result<Self> {
        let tensor_proto = match &attr.t {
            Some(value) => value,
            None => bail!(
                "attribute {} was of type TENSOR, but no tensor was found",
                attr.name
            ),
        };
        for dim in &tensor_proto.dims {
            if dim < &0 {
                bail!(
                    "attribute {} of type TENSOR has a negative dimension, which is unsupported",
                    attr.name
                )
            }
        }
        get_tensor(tensor_proto, &attr.name)
    }
}

pub(crate) fn get_attr_<'a>(
    node: &'a onnx::NodeProto,
    name: &str,
) -> Result<&'a onnx::AttributeProto> {
    match node.attribute.iter().find(|attr| attr.name == name) {
        None => {
            bail!(
                "cannot find the '{name}' attribute in '{}' for {}",
                node.op_type,
                node.name
            )
        }
        Some(dt) => Ok(dt),
    }
}

pub(crate) fn get_attr<'a, T: Attr + ?Sized>(
    node: &'a onnx::NodeProto,
    name: &str,
) -> Result<&'a T> {
    let attr = get_attr_(node, name)?;
    if attr.r#type() != T::TYPE {
        bail!(
            "unsupported type {:?} for '{name}' attribute in '{}' for {}",
            attr.r#type,
            node.op_type,
            node.name
        )
    }
    T::get(attr)
}

pub(crate) fn get_attr_opt<'a, T: Attr + ?Sized>(
    node: &'a onnx::NodeProto,
    name: &str,
) -> Result<Option<&'a T>> {
    match node.attribute.iter().find(|attr| attr.name == name) {
        None => Ok(None),
        Some(attr) => {
            if attr.r#type() != T::TYPE {
                bail!(
                    "unsupported type {:?} for '{name}' attribute in '{}' for {}",
                    attr.r#type,
                    node.op_type,
                    node.name
                )
            }
            let val = T::get(attr)?;
            Ok(Some(val))
        }
    }
}

pub(crate) fn get_attr_opt_owned<T: AttrOwned>(
    node: &onnx::NodeProto,
    name: &str,
) -> Result<Option<T>> {
    match node.attribute.iter().find(|attr| attr.name == name) {
        None => Ok(None),
        Some(attr) => {
            if attr.r#type() != T::TYPE {
                bail!(
                    "unsupported type {:?} for '{name}' attribute in '{}' for {}",
                    attr.r#type,
                    node.op_type,
                    node.name
                )
            }
            let val = T::get(attr)?;
            Ok(Some(val))
        }
    }
}

pub fn get_tensor(t: &onnx::TensorProto, name: &str) -> Result<Tensor> {
    let dims: Vec<usize> = t.dims.iter().map(|&x| x as usize).collect();
    match DataType::try_from(t.data_type) {
        Ok(DataType::Int32) => {
            let data: Vec<i64> = if t.int32_data.is_empty() {
                // `raw_data` is a `Vec<u8>`, whose buffer is aligned for BYTES: casting its
                // pointer to `*const i32` is undefined behaviour on the three quarters of
                // allocations that are not 4-byte aligned, and the bytes come from a file.
                // ONNX writes `raw_data` little-endian, so four bytes at a time is what it
                // means — and is safe.
                t.raw_data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|four| i64::from(i32::from_le_bytes(*four)))
                    .collect()
            } else {
                t.int32_data.iter().map(|v| *v as i64).collect()
            };
            let shape: Vec<usize> = if dims.iter().product::<usize>() == data.len() {
                dims
            } else {
                vec![data.len()]
            };
            Tensor::from_vec(data, shape.as_slice(), &Device::Cpu)
        }
        Ok(dt) => match dtype(dt) {
            Some(dt) => {
                if dt == DType::F32 && !t.float_data.is_empty() {
                    Tensor::from_slice(&t.float_data, dims.as_slice(), &Device::Cpu)
                } else if dt == DType::F64 && !t.double_data.is_empty() {
                    Tensor::from_slice(&t.double_data, dims.as_slice(), &Device::Cpu)
                } else if dt == DType::I64 && !t.int64_data.is_empty() {
                    Tensor::from_slice(&t.int64_data, dims.as_slice(), &Device::Cpu)
                } else {
                    Tensor::from_raw_buffer(
                        t.raw_data.as_slice(),
                        dt,
                        dims.as_slice(),
                        &Device::Cpu,
                    )
                }
            }
            None => {
                bail!("unsupported 'value' data-type {dt:?} for {name}")
            }
        },
        Err(_) => {
            bail!("unsupported 'value' data-type {} for {name}", t.data_type,)
        }
    }
}

// This function provides a direct evaluation of the proto.
// Longer-term, we should first convert the proto to an intermediate representation of the compute
// graph so as to make multiple evaluations more efficient.
// An example upside of this would be to remove intermediary values when they are not needed
// anymore.
/// Run a graph.
///
/// `inputs` is generic over anything that IS a value, so a caller with a
/// `HashMap<String, Tensor>` — which is every caller feeding a numeric model — passes
/// it unchanged, and a caller with text to feed passes that.
pub fn simple_eval<V: Into<Value>>(
    model: &onnx::ModelProto,
    inputs: HashMap<String, V>,
) -> Result<HashMap<String, Value>> {
    let graph = match &model.graph {
        None => bail!("no graph defined in proto"),
        Some(graph) => graph,
    };
    let mut values = Edges(inputs.into_iter().map(|(k, v)| (k, v.into())).collect());
    simple_eval_(graph, &mut values)
}

fn simple_eval_(graph: &onnx::GraphProto, values: &mut Edges) -> Result<HashMap<String, Value>> {
    let mut quant_tensors: HashMap<String, crate::quantized::RawQuantTensor> = HashMap::new();
    for t in graph.initializer.iter() {
        if let Some(qt) = crate::quantized::RawQuantTensor::from_proto(t)? {
            values.insert(t.name.to_string(), qt.placeholder_tensor()?);
            quant_tensors.insert(t.name.to_string(), qt);
        } else {
            let tensor = get_tensor(t, t.name.as_str())?;
            values.insert(t.name.to_string(), tensor);
        }
    }
    for input in graph.input.iter() {
        let input_type = match &input.r#type {
            Some(input_type) => input_type,
            None => continue,
        };
        let input_type = match &input_type.value {
            Some(input_type) => input_type,
            None => continue,
        };
        let tensor_type = match input_type {
            onnx::type_proto::Value::TensorType(tt) => tt,
            _ => continue,
        };

        let declared = match DataType::try_from(tensor_type.elem_type) {
            Ok(dt) => dt,
            type_ => bail!("unsupported input type {type_:?}"),
        };
        let tensor = match values.get(&input.name) {
            None => bail!("missing input {}", input.name),
            // A `tensor(string)` input carries text, whose element type is not a
            // `DType`. Its shape is checked the same way; there is no dtype to compare.
            Some(Value::Text(text)) if declared == DataType::String => {
                check_dims(&input.name, &tensor_type.shape, text.dims())?;
                continue;
            }
            Some(value) => value.tensor()?,
        };
        let dt = match dtype(declared) {
            Some(dt) => dt,
            None => bail!(
                "unsupported 'value' data-type {declared:?} for {}",
                input.name
            ),
        };
        check_dims(&input.name, &tensor_type.shape, tensor.dims())?;
        if dt != tensor.dtype() {
            bail!(
                "unexpected dtype for {}, got {:?}, expected {dt:?}",
                input.name,
                tensor.dtype()
            )
        }
    }
    // The nodes are topologically sorted so we can just process them in order.
    for node in graph.node.iter() {
        // `edge` is what is ON the edge; `get` is the tensor in it. Two accessors and
        // not one, because most operators here are arithmetic and cannot mean anything
        // over text or a table — calling `get` is how they say so, and the error names
        // what arrived instead of failing later inside a shape check.
        let edge = |input_name: &str| match values.get(input_name) {
            Some(value) => Ok(value),
            None => bail!("cannot find {input_name} for op '{}'", node.name),
        };
        let get = |input_name: &str| edge(input_name)?.tensor();
        let get_opt = |i: usize| {
            node.input
                .get(i)
                .filter(|s: &&String| !s.is_empty())
                .map(|s| get(s))
        };

        // The domain selects the operator set; `op_type` names an operator
        // inside it. Reading them together is what lets `ai.onnx.ml` exist
        // alongside `ai.onnx` without either shadowing the other.
        match Domain::of(node)? {
            Domain::Ml => {
                let outputs = {
                    let inputs = node
                        .input
                        .iter()
                        .map(|name| edge(name).cloned())
                        .collect::<Result<Vec<Value>>>()?;
                    crate::ml::eval(node, &inputs)?
                };
                for (name, value) in node.output.iter().zip(outputs) {
                    values.insert(name.clone(), value);
                }
                continue;
            }
            Domain::Microsoft => {
                let outputs = crate::quantized::eval_microsoft(node, &values.0, &quant_tensors)?;
                for (name, value) in node.output.iter().zip(outputs) {
                    values.insert(name.clone(), value);
                }
                continue;
            }
            Domain::Standard => {}
        }

        // TODO: Validate node.input for each operator.
        match node.op_type.as_str() {
            "Add" => {
                let input0 = get(&node.input[0])?;
                let input1 = get(&node.input[1])?;
                let output = input0.broadcast_add(input1)?;
                values.insert(node.output[0].clone(), output);
            }
            "Sub" => {
                let input0 = get(&node.input[0])?;
                let input1 = get(&node.input[1])?;
                let output = input0.broadcast_sub(input1)?;
                values.insert(node.output[0].clone(), output);
            }
            "Mul" => {
                let input0 = get(&node.input[0])?;
                let input1 = get(&node.input[1])?;
                let output = input0.broadcast_mul(input1)?;
                values.insert(node.output[0].clone(), output);
            }
            "Div" => {
                let input0 = get(&node.input[0])?;
                let input1 = get(&node.input[1])?;
                let output = input0.broadcast_div(input1)?;
                values.insert(node.output[0].clone(), output);
            }
            "Pow" => {
                let input0 = get(&node.input[0])?;
                let input1 = get(&node.input[1])?;
                // HACK: current implementation of broadcast_pow cannot handle negative base,
                // so we use powf where we can, which *does* correctly handle negative base.
                if let Ok(exp) = to_scalar_flexible::<f64>(&input1.to_dtype(DType::F64)?) {
                    let output = input0.powf(exp)?;
                    values.insert(node.output[0].clone(), output);
                } else {
                    let output = input0.broadcast_pow(input1)?;
                    values.insert(node.output[0].clone(), output);
                }
            }
            "Exp" => {
                let xs = get(&node.input[0])?;
                let output = xs.exp()?;
                values.insert(node.output[0].clone(), output);
            }
            "Equal" => {
                let input0 = get(&node.input[0])?;
                let input1 = get(&node.input[1])?;
                let output = input0.broadcast_eq(input1)?;
                values.insert(node.output[0].clone(), output);
            }
            "Not" => {
                let xs = get(&node.input[0])?;
                let xs = xs.eq(&xs.zeros_like()?)?;
                values.insert(node.output[0].clone(), xs);
            }
            "MatMul" => {
                let input0 = get(&node.input[0])?;
                let input1 = get(&node.input[1])?;
                let output = input0.broadcast_matmul(input1)?;
                values.insert(node.output[0].clone(), output);
            }
            "Reshape" => {
                let input0 = get(&node.input[0])?;
                let input1 = get(&node.input[1])?.to_vec1::<i64>()?;
                // A 0 in the target shape copies the corresponding input dimension, unless
                // allowzero=1, where it means a literal zero-length dimension.
                let allowzero = get_attr_opt::<i64>(node, "allowzero")?
                    .copied()
                    .unwrap_or(0)
                    == 1;
                if input1.iter().filter(|&&v| v == -1).count() > 1 {
                    bail!("Reshape: at most one dimension of the target shape can be -1")
                }
                // Resolve everything but -1 first: a copied 0 is part of the volume, so it
                // has to be in the product that -1 is inferred against.
                let mut resolved: Vec<Option<usize>> = Vec::with_capacity(input1.len());
                for (idx, &v) in input1.iter().enumerate() {
                    resolved.push(match v {
                        -1 => None,
                        0 if allowzero => Some(0),
                        0 => Some(input0.dim(idx)?),
                        v if v > 0 => Some(v as usize),
                        v => bail!("Reshape: invalid dimension {v} in target shape"),
                    });
                }
                let known: usize = resolved.iter().flatten().product();
                let input1 = resolved
                    .into_iter()
                    .map(|d| match d {
                        Some(d) => Ok(d),
                        // A -1 has no unique value when the rest of the volume is zero.
                        None if known == 0 => {
                            bail!("Reshape: -1 cannot be inferred when another dimension is zero")
                        }
                        None => Ok(input0.elem_count() / known),
                    })
                    .collect::<Result<Vec<usize>>>()?;
                let output = input0.reshape(input1)?;
                values.insert(node.output[0].clone(), output);
            }
            "LogSoftmax" => {
                let input = get(&node.input[0])?;
                let output = match get_attr_opt::<i64>(node, "axis")? {
                    None => hanzo_nn::ops::log_softmax(input, hanzo_ml::D::Minus1)?,
                    Some(&axis) => {
                        let axis = input.normalize_axis(axis)?;
                        hanzo_nn::ops::log_softmax(input, axis)?
                    }
                };
                values.insert(node.output[0].clone(), output);
            }
            "Softmax" => {
                let input = get(&node.input[0])?;
                let output = match get_attr_opt::<i64>(node, "axis")? {
                    None => hanzo_nn::ops::softmax_last_dim(input)?,
                    Some(&axis) => {
                        let axis = input.normalize_axis(axis)?;
                        hanzo_nn::ops::softmax(input, axis)?
                    }
                };
                values.insert(node.output[0].clone(), output);
            }
            "Transpose" => {
                let input = get(&node.input[0])?;
                let output = match get_attr_opt::<[i64]>(node, "perm")? {
                    None => input.t()?,
                    Some(perm) => {
                        let perm = perm.iter().map(|&v| v as usize).collect::<Vec<_>>();
                        input.permute(perm)?.contiguous()?
                    }
                };
                values.insert(node.output[0].clone(), output);
            }
            "Dropout" => {
                let input = get(&node.input[0])?;
                // Do not apply dropout at the moment, consider that we're only doing inference.
                values.insert(node.output[0].clone(), input.clone());
            }
            "MaxPool" => {
                // https://github.com/onnx/onnx/blob/main/docs/Operators.md#MaxPool
                let dilations = get_attr_opt::<[i64]>(node, "dilations")?;
                let kernel_shape = get_attr::<[i64]>(node, "kernel_shape")?;
                let pads = get_attr_opt::<[i64]>(node, "pads")?;
                let strides = get_attr_opt::<[i64]>(node, "strides")?;
                let auto_pad = get_attr_opt::<str>(node, "auto_pad")?;
                match auto_pad {
                    None | Some("NOTSET") => (),
                    Some(s) => bail!("unsupported auto_pad {s}"),
                };
                if let Some(d) = dilations {
                    if d.iter().any(|&v| v != 1) {
                        bail!("MaxPool with dilation != 1, {dilations:?}")
                    }
                }
                if let Some(d) = pads {
                    if d.iter().any(|&v| v != 0) {
                        bail!("MaxPool with pads != 0, {pads:?}")
                    }
                }
                let xs = get(&node.input[0])?;
                let (k1, k2) = match kernel_shape {
                    [k1, k2] => (*k1 as usize, *k2 as usize),
                    _ => bail!("only 2d MaxPool is supported, kernel shape {kernel_shape:?}"),
                };
                let ys = match strides {
                    None => xs.max_pool2d((k1, k2))?,
                    Some([s1, s2]) => {
                        xs.max_pool2d_with_stride((k1, k2), (*s1 as usize, *s2 as usize))?
                    }
                    Some(strides) => bail!("only 2d MaxPool is supported, strides {strides:?}"),
                };
                values.insert(node.output[0].clone(), ys);
            }
            "AveragePool" => {
                // https://github.com/onnx/onnx/blob/main/docs/Operators.md#AveragePool
                let dilations = get_attr_opt::<[i64]>(node, "dilations")?;
                let kernel_shape = get_attr::<[i64]>(node, "kernel_shape")?;
                let pads = get_attr_opt::<[i64]>(node, "pads")?;
                let strides = get_attr_opt::<[i64]>(node, "strides")?;
                let ceil_mode = get_attr_opt::<i64>(node, "ceil_mode")?
                    .copied()
                    .unwrap_or(0)
                    != 0;
                let count_include_pad = get_attr_opt::<i64>(node, "count_include_pad")?
                    .copied()
                    .unwrap_or(0)
                    != 0;
                let auto_pad = get_attr_opt::<str>(node, "auto_pad")?;
                match auto_pad {
                    None | Some("NOTSET") => (),
                    Some(s) => bail!("unsupported auto_pad {s}"),
                };
                if let Some(d) = dilations {
                    if d.iter().any(|&v| v != 1) {
                        bail!("AvgPool with dilation != 1, {dilations:?}")
                    }
                }
                let xs = get(&node.input[0])?;
                let ys = match kernel_shape {
                    [k1] => {
                        let k1 = *k1 as usize;
                        let s1 = match strides {
                            None => 1usize,
                            Some([s]) => *s as usize,
                            Some(s) => bail!("invalid 1d AvgPool strides {s:?}"),
                        };
                        let (p_pre, p_post) = match pads {
                            None => (0usize, 0usize),
                            Some([p]) => (*p as usize, *p as usize),
                            Some([p1, p2]) => (*p1 as usize, *p2 as usize),
                            Some(p) => bail!("invalid 1d AvgPool pads {p:?}"),
                        };
                        let mut x = if p_pre > 0 || p_post > 0 {
                            xs.pad_with_zeros(2, p_pre, p_post)?
                        } else {
                            xs.clone()
                        };
                        let l_eff = x.dim(2)?;
                        let out_l = if ceil_mode {
                            if l_eff <= k1 {
                                1
                            } else {
                                (l_eff - k1).div_ceil(s1) + 1
                            }
                        } else {
                            if l_eff < k1 {
                                bail!("AvgPool 1d padded len {l_eff} < kernel {k1}");
                            }
                            (l_eff - k1) / s1 + 1
                        };
                        let needed = (out_l - 1) * s1 + k1;
                        let tail_pad = needed.saturating_sub(l_eff);
                        if tail_pad > 0 {
                            x = x.pad_with_zeros(2, 0, tail_pad)?;
                        }
                        let mut pooled = x
                            .unsqueeze(3)?
                            .avg_pool2d_with_stride((k1, 1), (s1, 1))?
                            .squeeze(3)?;
                        if !count_include_pad && (p_pre > 0 || p_post > 0 || tail_pad > 0) {
                            let l_orig = xs.dim(2)?;
                            let orig_dt = pooled.dtype();
                            let mut scale_vec = Vec::with_capacity(out_l);
                            for oi in 0..out_l {
                                let w_start = oi * s1;
                                let w_end = w_start + k1;
                                let valid_start = w_start.max(p_pre);
                                let valid_end = w_end.min(p_pre + l_orig);
                                let valid = valid_end.saturating_sub(valid_start).max(1);
                                scale_vec.push((k1 as f32) / (valid as f32));
                            }
                            let sv = Tensor::from_vec(scale_vec, (1, 1, out_l), pooled.device())?
                                .to_dtype(orig_dt)?;
                            pooled = pooled.broadcast_mul(&sv)?;
                        }
                        pooled
                    }
                    [k1, k2] => {
                        if let Some(d) = pads {
                            if d.iter().any(|&v| v != 0) {
                                bail!("AvgPool 2d with pads != 0, {pads:?}")
                            }
                        }
                        if ceil_mode {
                            bail!("AvgPool 2d with ceil_mode=1 is not supported");
                        }
                        let (k1, k2) = (*k1 as usize, *k2 as usize);
                        match strides {
                            None => xs.avg_pool2d((k1, k2))?,
                            Some([s1, s2]) => {
                                xs.avg_pool2d_with_stride((k1, k2), (*s1 as usize, *s2 as usize))?
                            }
                            Some(strides) => {
                                bail!("only 1d/2d AvgPool is supported, strides {strides:?}")
                            }
                        }
                    }
                    _ => bail!("only 1d/2d AvgPool is supported, kernel shape {kernel_shape:?}"),
                };
                values.insert(node.output[0].clone(), ys);
            }
            "BatchNormalization" => {
                let training_mode = get_attr_opt::<i64>(node, "training_mode")?;
                if training_mode.copied().unwrap_or(0) != 0 {
                    bail!("training mode is not supported for BatchNorm")
                }
                let eps = get_attr_opt::<f32>(node, "epsilon")?
                    .copied()
                    .unwrap_or(1e-5);
                let xs = get(&node.input[0])?;
                let weight = get(&node.input[1])?;
                let bias = get(&node.input[2])?;
                let running_mean = get(&node.input[3])?;
                let running_var = get(&node.input[4])?;
                let target_shape: Vec<usize> = xs
                    .dims()
                    .iter()
                    .enumerate()
                    .map(|(idx, v)| if idx == 1 { *v } else { 1 })
                    .collect();
                let target_shape = target_shape.as_slice();
                let xs = xs
                    .broadcast_sub(&running_mean.reshape(target_shape)?)?
                    .broadcast_div(&(running_var.reshape(target_shape)? + eps as f64)?.sqrt()?)?;
                let weight = weight.reshape(target_shape)?;
                let bias = bias.reshape(target_shape)?;
                let xs = xs.broadcast_mul(&weight)?.broadcast_add(&bias)?;
                values.insert(node.output[0].clone(), xs);
            }
            "Squeeze" => {
                let xs = get(&node.input[0])?;
                let mut axes = if node.input.len() <= 1 {
                    // contract all the dimensions with size 1 except the batch dim.
                    xs.dims()
                        .iter()
                        .enumerate()
                        .flat_map(|(idx, &s)| if s == 1 && idx > 0 { Some(idx) } else { None })
                        .collect()
                } else {
                    get(&node.input[1])?
                        .to_vec1::<i64>()?
                        .iter()
                        .map(|&i| xs.normalize_axis(i))
                        .collect::<Result<Vec<_>>>()?
                };
                axes.sort();
                let mut xs = xs.clone();
                for &axis in axes.iter().rev() {
                    xs = xs.squeeze(axis)?
                }
                values.insert(node.output[0].clone(), xs);
            }
            // https://github.com/onnx/onnx/blob/main/docs/Operators.md#ConstantOfShape
            "ConstantOfShape" => {
                let input = get(&node.input[0])?;
                let value = get_attr_opt_owned::<Tensor>(node, "value")?.unwrap_or(Tensor::zeros(
                    (),
                    DType::F32,
                    &Device::Cpu,
                )?);

                let shape_vec: Vec<usize> = input
                    .to_vec1::<i64>()?
                    .iter()
                    .map(|&x| x as usize)
                    .collect();

                let xs = Tensor::ones(shape_vec, value.dtype(), input.device())?
                    .broadcast_mul(&value)?;
                values.insert(node.output[0].clone(), xs);
            }
            "Unsqueeze" => {
                let xs = get(&node.input[0])?;
                let axes = match get_attr_opt::<[i64]>(node, "axes")? {
                    Some(axis) => axis.to_vec(),
                    None => get(&node.input[1])?.to_vec1::<i64>()?,
                };
                let mut axes = axes
                    .iter()
                    .map(|&i| {
                        if i == xs.rank() as i64 {
                            Ok(xs.rank())
                        } else if i < 0 {
                            // normalize_axis doesn't work correctly here
                            // because we actually want normalized with respect
                            // to the final size, not the current (off by one)
                            Ok(xs.rank() - (-i as usize) + 1)
                        } else {
                            xs.normalize_axis(i)
                        }
                    })
                    .collect::<Result<Vec<_>>>()?;
                axes.sort();
                let mut xs = xs.clone();
                for &axis in axes.iter().rev() {
                    xs = xs.unsqueeze(axis)?
                }
                values.insert(node.output[0].clone(), xs);
            }
            // https://github.com/onnx/onnx/blob/main/docs/Operators.md#Max
            //
            // ONE variadic elementwise fold, four operators — Min, Max, Sum and Mean are
            // the same shape of thing and ONNX defines them together, so `Min` no longer
            // has an arm of its own. They arrive here through the CLASSICAL exporters
            // rather than the neural ones: skl2onnx wraps a classical node in `ai.onnx`
            // arithmetic, and an IsolationForest export clamps with `Max` while an SVC
            // export adds its pairwise scores with `Sum`.
            op @ ("Min" | "Max" | "Sum" | "Mean") => {
                let mut inputs = node.input.iter();
                let first = match inputs.next() {
                    Some(name) => get(name)?.clone(),
                    None => bail!("{op} in {} has no inputs", node.name),
                };
                let mut acc = first;
                for name in inputs {
                    let next = get(name)?;
                    acc = match op {
                        "Min" => acc.broadcast_minimum(next)?,
                        "Max" => acc.broadcast_maximum(next)?,
                        _ => acc.broadcast_add(next)?,
                    };
                }
                if op == "Mean" {
                    acc = (acc / node.input.len() as f64)?;
                }
                values.insert(node.output[0].clone(), acc);
            }
            "Clip" => {
                let xs = get(&node.input[0])?;
                let xs = if let Some(mins) = get_opt(1) {
                    xs.broadcast_maximum(mins?)?
                } else {
                    xs.clone()
                };
                let xs = if let Some(maxs) = get_opt(2) {
                    xs.broadcast_minimum(maxs?)?
                } else {
                    xs.clone()
                };
                values.insert(node.output[0].clone(), xs);
            }
            "Gather" => {
                // https://github.com/onnx/onnx/blob/main/docs/Operators.md#Gather
                let xs = get(&node.input[0])?;
                let indices = get(&node.input[1])?;
                let axis = get_attr_opt::<i64>(node, "axis")?.copied().unwrap_or(0);
                let axis = xs.normalize_axis(axis)?;

                // index_select does not support negative indices, so normalize them
                // to positive indices.
                let indices = &{
                    let zeros = Tensor::zeros(indices.shape(), indices.dtype(), indices.device())?;
                    let max = Tensor::new(xs.dims()[axis] as i64, indices.device())?
                        .to_dtype(indices.dtype())?;
                    let mask = indices.lt(&zeros)?;
                    mask.to_dtype(indices.dtype())?
                        .broadcast_mul(&max)?
                        .add(indices)?
                };

                // In Pytorch or Numpy this can be done by indexing the xs tensor using the indices
                // tensor directly, but hanzo-ml does not support tensor indexing at the moment, so
                // some workarounds must be done.
                let xs = match indices.dims() {
                    [] => {
                        let index = read_i64_scalar(indices)?;
                        if index < 0 {
                            bail!("Gather negative scalar index {index} after normalization");
                        }
                        xs.narrow(axis, index as usize, 1)?.squeeze(axis)?
                    }
                    [_] => xs.index_select(indices, axis)?,
                    idx_dims => {
                        let flat_idx = indices.flatten_all()?;
                        let gathered = xs.index_select(&flat_idx, axis)?;
                        let xs_dims = xs.dims();
                        let mut out_dims = Vec::with_capacity(xs_dims.len() - 1 + idx_dims.len());
                        out_dims.extend_from_slice(&xs_dims[..axis]);
                        out_dims.extend_from_slice(idx_dims);
                        out_dims.extend_from_slice(&xs_dims[axis + 1..]);
                        gathered.reshape(out_dims)?
                    }
                };
                values.insert(node.output[0].clone(), xs);
            }
            // https://onnx.ai/onnx/operators/onnx__GatherElements.html#gatherelements
            // A Note to fellow lurkers:
            // The numpy based `gather_elements` implementation in `onnx` tests [here](https://github.com/onnx/onnx/blob/main/onnx/backend/test/case/node/gatherelements.py)
            // and examples is incorrect.
            // Use `torch.gather` for the validating/ verifying against the proper behaviour
            "GatherElements" => {
                let data = get(&node.input[0])?;
                let indices = get(&node.input[1])?;

                let rank = data.rank();
                if rank != indices.rank() {
                    bail!("indices must have same rank as input data. Data rank [{}] != indices rank [{}]", data.rank(), indices.rank());
                }

                let axis = {
                    let axis_i64 = get_attr_opt::<i64>(node, "axis")?.copied().unwrap_or(0);
                    let axis = data.normalize_axis(axis_i64)?;

                    if axis >= rank {
                        bail!(
                            "axis ({}) out of accepted range [-rank, rank-1] which was [-{rank}, {}]",
                            axis_i64,
                            rank - 1
                        )
                    }

                    axis
                };

                // index_select does not support negative indices, so normalize them
                // to positive indices.
                let indices = &{
                    let zeros = Tensor::zeros(indices.shape(), indices.dtype(), indices.device())?;
                    let max = Tensor::new(data.dims()[axis] as i64, indices.device())?
                        .to_dtype(indices.dtype())?;
                    let mask = indices.lt(&zeros)?;
                    mask.to_dtype(indices.dtype())?
                        .broadcast_mul(&max)?
                        .add(indices)?
                };

                values.insert(node.output[0].clone(), data.gather(indices, axis)?);
            }
            "Shape" => {
                // https://github.com/onnx/onnx/blob/main/docs/Operators.md#Shape
                let xs = get(&node.input[0])?;
                let start = get_attr_opt::<i64>(node, "start")?.copied().unwrap_or(0);
                let end = get_attr_opt::<i64>(node, "end")?.copied().unwrap_or(-1);
                let start = xs.normalize_axis(start)?;
                let end = xs.normalize_axis(end)?;
                let mut dims = vec![];
                for idx in start..=end {
                    dims.push(xs.dim(idx)? as i64)
                }
                let dims = Tensor::from_vec(dims, xs.rank(), xs.device())?;
                values.insert(node.output[0].clone(), dims);
            }
            // https://github.com/onnx/onnx/blob/main/docs/Operators.md#Size
            "Size" => {
                let data = get(&node.input[0])?;
                let size: usize = data.dims().iter().product();
                let output = Tensor::from_slice(&[size as i64], (), data.device())?;
                values.insert(node.output[0].clone(), output);
            }
            // https://github.com/onnx/onnx/blob/main/docs/Operators.md#Sqrt
            "Sqrt" => {
                let xs = get(&node.input[0])?;
                let output = xs.sqrt()?;
                values.insert(node.output[0].clone(), output);
            }
            // https://github.com/onnx/onnx/blob/main/docs/Operators.md#Range
            "Range" => {
                let start = get(&node.input[0])?;
                let limit = get(&node.input[1])?;
                let delta = get(&node.input[2])?;

                macro_rules! arange_step {
                    ($t: ty) => {
                        Tensor::arange_step(
                            to_vec0_flexible::<$t>(start)?,
                            to_vec0_flexible::<$t>(limit)?,
                            to_vec0_flexible::<$t>(delta)?,
                            &Device::Cpu,
                        )?
                    };
                }

                let output = match start.dtype() {
                    DType::U8 => arange_step!(u8),
                    DType::U32 => arange_step!(u32),
                    DType::I64 => arange_step!(i64),
                    DType::BF16 => arange_step!(f32),
                    DType::F16 => arange_step!(f32),
                    DType::F32 => arange_step!(f32),
                    DType::F64 => arange_step!(f64),
                    DType::F8E4M3 => arange_step!(f32),
                    DType::I32
                    | DType::I16
                    | DType::F6E2M3
                    | DType::F6E3M2
                    | DType::F4
                    | DType::F8E8M0 => {
                        bail!("unsupported Range type i32/i16/f6e2m3/f6e3m2/f4/f8e8m0")
                    }
                    dt => bail!("unsupported Range dtype {dt:?}"),
                };

                values.insert(node.output[0].clone(), output);
            }
            // https://github.com/onnx/onnx/blob/main/docs/Operators.md#Greater
            "Greater" => {
                let a = get(&node.input[0])?;
                let b = get(&node.input[1])?;

                let output = a.broadcast_gt(b)?;
                values.insert(node.output[0].clone(), output);
            }
            // https://github.com/onnx/onnx/blob/main/docs/Operators.md#Less
            "Less" => {
                let a = get(&node.input[0])?;
                let b = get(&node.input[1])?;

                let output = a.broadcast_lt(b)?;
                values.insert(node.output[0].clone(), output);
            }
            // https://github.com/onnx/onnx/blob/main/docs/Operators.md#LessOrEqual
            "LessOrEqual" => {
                let a = get(&node.input[0])?;
                let b = get(&node.input[1])?;

                let output = a.broadcast_le(b)?;
                values.insert(node.output[0].clone(), output);
            }
            // https://github.com/onnx/onnx/blob/main/docs/Operators.md#GreaterOrEqual
            "GreaterOrEqual" => {
                let a = get(&node.input[0])?;
                let b = get(&node.input[1])?;

                let output = a.broadcast_ge(b)?;
                values.insert(node.output[0].clone(), output);
            }
            // https://github.com/onnx/onnx/blob/main/docs/Operators.md#Log
            "Log" => {
                let a = get(&node.input[0])?;

                let output = a.log()?;
                values.insert(node.output[0].clone(), output);
            }
            // https://github.com/onnx/onnx/blob/main/docs/Operators.md#Where
            "Where" => {
                let cond = get(&node.input[0])?;
                let a = get(&node.input[1])?;
                let b = get(&node.input[2])?;

                // where_cond requires that all inputs are the same shape.
                // In contrast, the Where op in ONNX only requires that they are broadcastable.
                let shape = broadcast_shape_from_many(&[cond.dims(), a.dims(), b.dims()])?;
                let cond = cond.broadcast_as(shape.clone())?;
                let a = a.broadcast_as(shape.clone())?;
                let b = b.broadcast_as(shape)?;
                let output = cond.where_cond(&a, &b)?;
                values.insert(node.output[0].clone(), output);
            }
            "Conv" => {
                // https://github.com/onnx/onnx/blob/main/docs/Operators.md#Conv
                let dilations = get_attr_opt::<[i64]>(node, "dilations")?;
                let groups = get_attr_opt::<i64>(node, "group")?.copied().unwrap_or(1);
                let _kernel_shape = get_attr_opt::<[i64]>(node, "kernel_shape")?;
                let pads = get_attr_opt::<[i64]>(node, "pads")?;
                let strides = get_attr_opt::<[i64]>(node, "strides")?;
                let auto_pad = get_attr_opt::<str>(node, "auto_pad")?;
                match auto_pad {
                    None | Some("NOTSET") => (),
                    Some(s) => bail!("unsupported auto_pad {s}"),
                };
                let xs = get(&node.input[0])?;
                let ws = get(&node.input[1])?;
                let ys = match ws.rank() {
                    3 => {
                        let (pads, xs) = match pads {
                            None => (0, xs.clone()),
                            Some([p]) => (*p as usize, xs.clone()),
                            Some([p1, p2]) => {
                                if p1 != p2 {
                                    (0usize, xs.pad_with_zeros(2, *p1 as usize, *p2 as usize)?)
                                } else {
                                    (*p1 as usize, xs.clone())
                                }
                            }
                            Some(pads) => {
                                bail!("more pads than expected in conv1d {pads:?} {}", node.name)
                            }
                        };
                        let strides = match strides {
                            None => 1,
                            Some([p]) => *p as usize,
                            Some(s) => {
                                bail!("more strides than expected in conv1d {s:?} {}", node.name)
                            }
                        };
                        let dilations = match dilations {
                            None => 1,
                            Some([p]) => *p as usize,
                            Some(s) => {
                                bail!("more dilations than expected in conv1d {s:?} {}", node.name)
                            }
                        };
                        let l_in = xs.dim(2)?;
                        let k_size = ws.dim(2)?;
                        let eff_k = dilations * (k_size - 1) + 1;
                        if l_in + 2 * pads < eff_k {
                            bail!(
                                "Conv1D {} input len {l_in} + 2*pads ({pads}) < effective kernel {eff_k} (k={k_size}, dilation={dilations}, xs={:?}, ws={:?})",
                                node.name,
                                xs.dims(),
                                ws.dims()
                            );
                        }
                        xs.conv1d(ws, pads, strides, dilations, groups as usize)?
                    }
                    4 => {
                        let (pads, xs) = match pads {
                            None => (0, xs.clone()),
                            Some([p]) => (*p as usize, xs.clone()),
                            Some(&[p1, p2, p3, p4]) => {
                                let p1 = p1 as usize;
                                let p2 = p2 as usize;
                                let p3 = p3 as usize;
                                let p4 = p4 as usize;
                                if p1 != p2 || p1 != p3 || p1 != p4 {
                                    (0, xs.pad_with_zeros(2, p1, p3)?.pad_with_zeros(3, p2, p4)?)
                                } else {
                                    (p1, xs.clone())
                                }
                            }
                            Some(pads) => {
                                bail!("more pads than expected in conv2d {pads:?} {}", node.name)
                            }
                        };
                        let (stride_h, stride_w) = match strides {
                            None => (1usize, 1usize),
                            Some([p]) => (*p as usize, *p as usize),
                            Some([p1, p2]) => (*p1 as usize, *p2 as usize),
                            Some(s) => {
                                bail!("more strides than expected in conv2d {s:?} {}", node.name)
                            }
                        };
                        let dilations = match dilations {
                            None => 1,
                            Some([p]) => *p as usize,
                            Some([p1, p2]) => {
                                if p1 != p2 {
                                    bail!(
                                        "dilations have to be the same on both axis {pads:?} {}",
                                        node.name
                                    )
                                }
                                *p1 as usize
                            }
                            Some(s) => {
                                bail!("more dilations than expected in conv2d {s:?} {}", node.name)
                            }
                        };
                        if stride_h == stride_w {
                            xs.conv2d(ws, pads, stride_h, dilations, groups as usize)?
                        } else {
                            let mut conv = xs.conv2d(ws, pads, 1, dilations, groups as usize)?;
                            if stride_h > 1 {
                                let h = conv.dim(2)?;
                                let ih = Tensor::arange_step(
                                    0i64,
                                    h as i64,
                                    stride_h as i64,
                                    conv.device(),
                                )?;
                                conv = conv.index_select(&ih, 2)?;
                            }
                            if stride_w > 1 {
                                let w = conv.dim(3)?;
                                let iw = Tensor::arange_step(
                                    0i64,
                                    w as i64,
                                    stride_w as i64,
                                    conv.device(),
                                )?;
                                conv = conv.index_select(&iw, 3)?;
                            }
                            conv
                        }
                    }
                    rank => bail!(
                        "unsupported rank for weight matrix {rank} in conv {}",
                        node.name
                    ),
                };
                let ys = if node.input.len() > 2 {
                    let bs = get(&node.input[2])?;
                    let mut bs_shape = vec![1; ys.rank()];
                    bs_shape[1] = bs.elem_count();
                    ys.broadcast_add(&bs.reshape(bs_shape)?)?
                } else {
                    ys
                };
                values.insert(node.output[0].clone(), ys);
            }
            "ConvTranspose" => {
                // https://onnx.ai/onnx/operators/onnx__ConvTranspose.html#convtranspose
                let dilations = get_attr_opt::<[i64]>(node, "dilations")?;
                let groups = get_attr_opt::<i64>(node, "group")?.copied().unwrap_or(1) as usize;
                let pads = get_attr_opt::<[i64]>(node, "pads")?;
                let strides = get_attr_opt::<[i64]>(node, "strides")?;
                let output_padding = get_attr_opt::<[i64]>(node, "output_padding")?;
                let output_shape = get_attr_opt::<[i64]>(node, "output_shape")?;
                let auto_pad = get_attr_opt::<str>(node, "auto_pad")?;
                match auto_pad {
                    None | Some("NOTSET") => (),
                    Some(s) => bail!("unsupported ConvTranspose auto_pad {s}"),
                }
                let xs = get(&node.input[0])?;
                let ws = get(&node.input[1])?;
                let ys = match ws.rank() {
                    3 => {
                        let stride = match strides {
                            None => 1usize,
                            Some([s]) => *s as usize,
                            Some(s) => bail!("ConvTranspose 1D invalid strides {s:?}"),
                        };
                        let dilation = match dilations {
                            None => 1usize,
                            Some([d]) => *d as usize,
                            Some(d) => bail!("ConvTranspose 1D invalid dilations {d:?}"),
                        };
                        let opad = match output_padding {
                            None => 0usize,
                            Some([p]) => *p as usize,
                            Some(p) => bail!("ConvTranspose 1D invalid output_padding {p:?}"),
                        };
                        let (p1, p2) = match pads {
                            None => (0usize, 0usize),
                            Some([p]) => (*p as usize, *p as usize),
                            Some([a, b]) => (*a as usize, *b as usize),
                            Some(p) => bail!("ConvTranspose 1D invalid pads {p:?}"),
                        };
                        if xs.dim(2)? == 0 {
                            bail!(
                                "ConvTranspose 1D {} received empty temporal input {:?}",
                                node.name,
                                xs.dims()
                            );
                        }
                        if p1 == p2 && output_shape.is_none() {
                            xs.conv_transpose1d(ws, p1, opad, stride, dilation, groups)?
                        } else {
                            let full =
                                xs.conv_transpose1d(ws, 0, opad, stride, dilation, groups)?;
                            let total_len = full.dim(2)?;
                            let (trim_l, target_len) = if let Some([.., os]) = output_shape {
                                let tgt = *os as usize;
                                let total_pad = total_len.saturating_sub(tgt);
                                (total_pad / 2, tgt)
                            } else {
                                (p1, total_len.saturating_sub(p1 + p2))
                            };
                            full.narrow(2, trim_l, target_len)?
                        }
                    }
                    4 => {
                        let (sh, sw) = match strides {
                            None => (1usize, 1usize),
                            Some([s]) => (*s as usize, *s as usize),
                            Some([s1, s2]) => (*s1 as usize, *s2 as usize),
                            Some(s) => bail!("ConvTranspose 2D invalid strides {s:?}"),
                        };
                        let (dh, dw) = match dilations {
                            None => (1usize, 1usize),
                            Some([d]) => (*d as usize, *d as usize),
                            Some(d) => bail!("ConvTranspose 2D invalid dilations {d:?}"),
                        };
                        let (oph, opw) = match output_padding {
                            None => (0usize, 0usize),
                            Some([p]) => (*p as usize, *p as usize),
                            Some([p1, p2]) => (*p1 as usize, *p2 as usize),
                            Some(p) => bail!("ConvTranspose 2D invalid output_padding {p:?}"),
                        };
                        if sh != sw || dh != dw || oph != opw {
                            bail!("ConvTranspose 2D requires isotropic stride/dilation/output_padding");
                        }
                        let (pt, pl, pb, pr) = match pads {
                            None => (0usize, 0usize, 0usize, 0usize),
                            Some([p]) => (*p as usize, *p as usize, *p as usize, *p as usize),
                            Some(&[a, b, c, d]) => (a as usize, b as usize, c as usize, d as usize),
                            Some(p) => bail!("ConvTranspose 2D invalid pads {p:?}"),
                        };
                        let conv2d_grouped = |pad: usize| -> Result<Tensor> {
                            if groups == 1 {
                                xs.conv_transpose2d(ws, pad, oph, sh, dh)
                            } else {
                                let x_chunks = xs.chunk(groups, 1)?;
                                let w_chunks = ws.chunk(groups, 0)?;
                                let out_chunks = x_chunks
                                    .iter()
                                    .zip(&w_chunks)
                                    .map(|(xb, wb)| xb.conv_transpose2d(wb, pad, oph, sh, dh))
                                    .collect::<Result<Vec<_>>>()?;
                                Tensor::cat(&out_chunks, 1)
                            }
                        };
                        if pt == pl && pt == pb && pt == pr && output_shape.is_none() {
                            conv2d_grouped(pt)?
                        } else {
                            let full = conv2d_grouped(0)?;
                            let h = full.dim(2)?;
                            let w = full.dim(3)?;
                            full.narrow(2, pt, h.saturating_sub(pt + pb))?.narrow(
                                3,
                                pl,
                                w.saturating_sub(pl + pr),
                            )?
                        }
                    }
                    rank => bail!(
                        "unsupported weight rank {rank} in ConvTranspose {}",
                        node.name
                    ),
                };
                let ys = if let Some(b_name) = node.input.get(2).filter(|s| !s.is_empty()) {
                    let bs = get(b_name)?;
                    let mut bs_shape = vec![1; ys.rank()];
                    bs_shape[1] = bs.elem_count();
                    ys.broadcast_add(&bs.reshape(bs_shape)?)?
                } else {
                    ys
                };
                values.insert(node.output[0].clone(), ys);
            }
            "Concat" => {
                // https://github.com/onnx/onnx/blob/main/docs/Operators.md#Concat
                let inputs = node
                    .input
                    .iter()
                    .map(|n| Ok(get(n.as_str())?.clone()))
                    .collect::<Result<Vec<Tensor>>>()?;
                let axis: i64 = *get_attr(node, "axis")?;
                if inputs.is_empty() {
                    bail!("empty concat")
                };
                // Find minimum rank among inputs and squeeze trailing singleton dims to match
                let min_rank = inputs.iter().map(|t| t.rank()).min().unwrap();
                let inputs: Vec<_> = inputs
                    .into_iter()
                    .map(|t| {
                        let mut t = t;
                        while t.rank() > min_rank {
                            let last_dim = t.rank() - 1;
                            if t.dims()[last_dim] == 1 {
                                t = t.squeeze(last_dim).unwrap_or(t);
                            } else {
                                break;
                            }
                        }
                        t
                    })
                    .collect();
                let axis = inputs[0].normalize_axis(axis)?;
                let output = Tensor::cat(&inputs, axis).map_err(|e| {
                    let shapes: Vec<_> = inputs.iter().map(|t| format!("{:?}", t.dims())).collect();
                    hanzo_ml::Error::Msg(format!(
                        "Concat failed for node '{}': {} (input shapes: {:?})",
                        node.name, e, shapes
                    ))
                })?;
                values.insert(node.output[0].clone(), output);
            }
            "Abs" => {
                let input = get(&node.input[0])?;
                let output = input.abs()?;
                values.insert(node.output[0].clone(), output);
            }
            "Cos" => {
                let input = get(&node.input[0])?;
                let output = input.cos()?;
                values.insert(node.output[0].clone(), output);
            }
            "Sin" => {
                let input = get(&node.input[0])?;
                let output = input.sin()?;
                values.insert(node.output[0].clone(), output);
            }
            "Neg" => {
                let input = get(&node.input[0])?;
                // neg() not implemented for i64, work around with multiply by -1
                let output = if input.dtype() == DType::I64 {
                    let minus_one =
                        Tensor::new(&[-1i64], input.device())?.broadcast_as(input.shape())?;
                    input.mul(&minus_one)?
                } else {
                    input.neg()?
                };
                values.insert(node.output[0].clone(), output);
            }
            "Erf" => {
                let input = get(&node.input[0])?;
                let output = input.erf()?;
                values.insert(node.output[0].clone(), output);
            }
            "Tanh" => {
                let input = get(&node.input[0])?;
                let output = input.tanh()?;
                values.insert(node.output[0].clone(), output);
            }
            "Sigmoid" => {
                let input = get(&node.input[0])?;
                let output = hanzo_nn::ops::sigmoid(input)?;
                values.insert(node.output[0].clone(), output);
            }
            "Gelu" => {
                let input = get(&node.input[0])?;
                let output = input.gelu_erf()?;
                values.insert(node.output[0].clone(), output);
            }
            "Relu" => {
                let input = get(&node.input[0])?;
                let output = input.relu()?;
                values.insert(node.output[0].clone(), output);
            }
            "PRelu" => {
                // https://onnx.ai/onnx/operators/onnx__PRelu.html
                let input = get(&node.input[0])?;
                let slope = get(&node.input[1])?;

                let output = PReLU::new(slope.clone(), false).forward(input)?;
                values.insert(node.output[0].clone(), output);
            }
            "Ceil" => {
                let input = get(&node.input[0])?;
                let output = input.ceil()?;
                values.insert(node.output[0].clone(), output);
            }
            "Floor" => {
                let input = get(&node.input[0])?;
                let output = input.floor()?;
                values.insert(node.output[0].clone(), output);
            }
            "Round" => {
                let input = get(&node.input[0])?;
                let output = input.round()?;
                values.insert(node.output[0].clone(), output);
            }
            "Reciprocal" => {
                let input = get(&node.input[0])?;
                let output = input.recip()?;
                values.insert(node.output[0].clone(), output);
            }
            "IsNaN" => {
                let input = get(&node.input[0])?;
                let output = input.ne(input)?;
                values.insert(node.output[0].clone(), output);
            }
            "Elu" => {
                let input = get(&node.input[0])?;
                let alpha = get_attr_opt::<f32>(node, "alpha")?.copied().unwrap_or(1.0) as f64;
                let output = input.elu(alpha)?;
                values.insert(node.output[0].clone(), output);
            }
            "Softplus" => {
                let input = get(&node.input[0])?;
                let zero = input.zeros_like()?;
                let pos = input.maximum(&zero)?;
                let abs_neg = input.abs()?.neg()?;
                let tail = (abs_neg.exp()? + 1.0)?.log()?;
                let output = pos.add(&tail)?;
                values.insert(node.output[0].clone(), output);
            }
            "Mod" => {
                let a = get(&node.input[0])?;
                let b = get(&node.input[1])?;
                let fmod = get_attr_opt::<i64>(node, "fmod")?.copied().unwrap_or(0) != 0;
                let out_shape = broadcast_shape(a.dims(), b.dims())?;
                let a_b = a.broadcast_as(out_shape.as_slice())?;
                let b_b = b.broadcast_as(out_shape.as_slice())?;
                let dt = a.dtype();
                let output = if dt.is_int() {
                    let av = read_i64_vec(&a_b.flatten_all()?)?;
                    let bv = read_i64_vec(&b_b.flatten_all()?)?;
                    let rem: Vec<i64> = av
                        .into_iter()
                        .zip(bv)
                        .map(|(x, y)| {
                            if y == 0 {
                                0
                            } else if fmod {
                                x % y
                            } else {
                                let r = x % y;
                                if r != 0 && (r < 0) != (y < 0) {
                                    r + y
                                } else {
                                    r
                                }
                            }
                        })
                        .collect();
                    Tensor::from_vec(rem, out_shape.as_slice(), a.device())?.to_dtype(dt)?
                } else {
                    let av = a_b.to_dtype(DType::F64)?.flatten_all()?.to_vec1::<f64>()?;
                    let bv = b_b.to_dtype(DType::F64)?.flatten_all()?.to_vec1::<f64>()?;
                    let rem: Vec<f64> = av
                        .into_iter()
                        .zip(bv)
                        .map(|(x, y)| if fmod { x % y } else { x - y * (x / y).floor() })
                        .collect();
                    Tensor::from_vec(rem, out_shape.as_slice(), a.device())?.to_dtype(dt)?
                };
                values.insert(node.output[0].clone(), output);
            }
            "RandomNormalLike" => {
                let input = get(&node.input[0])?;
                let mean = get_attr_opt::<f32>(node, "mean")?.copied().unwrap_or(0.0) as f64;
                let scale = get_attr_opt::<f32>(node, "scale")?.copied().unwrap_or(1.0) as f64;
                let dt = match get_attr_opt::<i64>(node, "dtype")?.copied() {
                    Some(dt_i) => DataType::try_from(dt_i as i32)
                        .ok()
                        .and_then(dtype)
                        .unwrap_or(input.dtype()),
                    None => input.dtype(),
                };
                let output =
                    Tensor::randn(mean, scale, input.shape(), input.device())?.to_dtype(dt)?;
                values.insert(node.output[0].clone(), output);
            }
            "RandomUniformLike" => {
                let input = get(&node.input[0])?;
                let low = get_attr_opt::<f32>(node, "low")?.copied().unwrap_or(0.0) as f64;
                let high = get_attr_opt::<f32>(node, "high")?.copied().unwrap_or(1.0) as f64;
                let dt = match get_attr_opt::<i64>(node, "dtype")?.copied() {
                    Some(dt_i) => DataType::try_from(dt_i as i32)
                        .ok()
                        .and_then(dtype)
                        .unwrap_or(input.dtype()),
                    None => input.dtype(),
                };
                let output =
                    Tensor::rand(low, high, input.shape(), input.device())?.to_dtype(dt)?;
                values.insert(node.output[0].clone(), output);
            }
            "LayerNormalization" => {
                let x = get(&node.input[0])?;
                let scale = get(&node.input[1])?;
                let bias = get_opt(2);
                let raw_axis = get_attr_opt::<i64>(node, "axis")?.copied().unwrap_or(-1);
                let axis = x.normalize_axis(raw_axis)?;
                let eps = get_attr_opt::<f32>(node, "epsilon")?
                    .copied()
                    .unwrap_or(1e-5) as f64;
                let x_dims = x.dims().to_vec();
                let orig_dt = x.dtype();
                let outer: usize = x_dims[..axis].iter().product::<usize>().max(1);
                let inner: usize = x_dims[axis..].iter().product::<usize>().max(1);
                let x_2d = x.to_dtype(DType::F32)?.reshape((outer, inner))?;
                let mean = x_2d.mean_keepdim(1)?;
                let centered = x_2d.broadcast_sub(&mean)?;
                let var = centered.sqr()?.mean_keepdim(1)?;
                let inv_std = (var + eps)?.sqrt()?.recip()?;
                let norm = centered
                    .broadcast_mul(&inv_std)?
                    .reshape(x_dims.as_slice())?
                    .to_dtype(orig_dt)?;
                let mut y = norm.broadcast_mul(&scale.to_dtype(orig_dt)?)?;
                if let Some(b_res) = bias {
                    y = y.broadcast_add(&b_res?.to_dtype(orig_dt)?)?;
                }
                values.insert(node.output[0].clone(), y);
                if let Some(mean_out) = node.output.get(1).filter(|s| !s.is_empty()) {
                    let mut stat_shape = x_dims[..axis].to_vec();
                    stat_shape.resize(x_dims.len(), 1);
                    values.insert(mean_out.clone(), mean.reshape(stat_shape.as_slice())?);
                }
                if let Some(inv_out) = node.output.get(2).filter(|s| !s.is_empty()) {
                    let mut stat_shape = x_dims[..axis].to_vec();
                    stat_shape.resize(x_dims.len(), 1);
                    values.insert(inv_out.clone(), inv_std.reshape(stat_shape.as_slice())?);
                }
            }
            "NonZero" => {
                let x = get(&node.input[0])?;
                let dims = x.dims();
                let rank = dims.len();
                let vals = x.to_dtype(DType::F64)?.flatten_all()?.to_vec1::<f64>()?;
                let mut nz_indices = Vec::new();
                for (flat, &v) in vals.iter().enumerate() {
                    if v != 0.0 {
                        nz_indices.push(flat);
                    }
                }
                let nnz = nz_indices.len();
                let eff_rank = rank.max(1);
                let mut out_data = vec![0i64; eff_rank * nnz];
                if rank == 0 {
                    // Scalar non-zero has single coordinate 0 (though ONNX typically gives rank >= 1).
                    out_data.fill(0);
                } else {
                    let mut strides = vec![1usize; rank];
                    for d in (0..rank.saturating_sub(1)).rev() {
                        strides[d] = strides[d + 1] * dims[d + 1];
                    }
                    for (col, &flat) in nz_indices.iter().enumerate() {
                        let mut rem = flat;
                        for d in 0..rank {
                            out_data[d * nnz + col] = (rem / strides[d]) as i64;
                            rem %= strides[d];
                        }
                    }
                }
                let output = Tensor::from_vec(out_data, (eff_rank, nnz), x.device())?;
                values.insert(node.output[0].clone(), output);
            }
            "ReduceProd" => {
                let input = get(&node.input[0])?;
                let axes_t = get_opt(1);
                let keepdims = get_attr_opt::<i64>(node, "keepdims")?.copied().unwrap_or(1) == 1;
                let noop_with_empty_axes = get_attr_opt::<i64>(node, "noop_with_empty_axes")?
                    .copied()
                    .unwrap_or(0);
                let axes = resolve_reduce_axes(node, axes_t, input.rank(), noop_with_empty_axes)?;
                let output = if axes.is_empty() {
                    input.clone()
                } else {
                    let dims = input.dims();
                    let rank = dims.len();
                    let mut out_dims = Vec::with_capacity(rank);
                    let mut reduce_mask = vec![false; rank];
                    for &a in &axes {
                        reduce_mask[a] = true;
                    }
                    for (d, &sz) in dims.iter().enumerate() {
                        if reduce_mask[d] {
                            if keepdims {
                                out_dims.push(1);
                            }
                        } else {
                            out_dims.push(sz);
                        }
                    }
                    let mut keep_dims_shape = Vec::with_capacity(rank);
                    for (d, &sz) in dims.iter().enumerate() {
                        keep_dims_shape.push(if reduce_mask[d] { 1 } else { sz });
                    }
                    let out_len: usize = keep_dims_shape.iter().product::<usize>().max(1);
                    let in_strides = {
                        let mut s = vec![1usize; rank];
                        for d in (0..rank.saturating_sub(1)).rev() {
                            s[d] = s[d + 1] * dims[d + 1];
                        }
                        s
                    };
                    let out_strides = {
                        let mut s = vec![1usize; rank];
                        for d in (0..rank.saturating_sub(1)).rev() {
                            s[d] = s[d + 1] * keep_dims_shape[d + 1];
                        }
                        s
                    };
                    let orig_dt = input.dtype();
                    if orig_dt.is_int() {
                        let vals = read_i64_vec(&input.flatten_all()?)?;
                        let mut acc = vec![1i64; out_len];
                        for (idx, &v) in vals.iter().enumerate() {
                            let mut rem = idx;
                            let mut out_idx = 0usize;
                            for d in 0..rank {
                                let c = rem / in_strides[d];
                                rem %= in_strides[d];
                                if !reduce_mask[d] {
                                    out_idx += c * out_strides[d];
                                }
                            }
                            acc[out_idx] = acc[out_idx].wrapping_mul(v);
                        }
                        Tensor::from_vec(acc, out_dims.as_slice(), input.device())?
                            .to_dtype(orig_dt)?
                    } else {
                        let vals = input
                            .to_dtype(DType::F64)?
                            .flatten_all()?
                            .to_vec1::<f64>()?;
                        let mut acc = vec![1.0f64; out_len];
                        for (idx, &v) in vals.iter().enumerate() {
                            let mut rem = idx;
                            let mut out_idx = 0usize;
                            for d in 0..rank {
                                let c = rem / in_strides[d];
                                rem %= in_strides[d];
                                if !reduce_mask[d] {
                                    out_idx += c * out_strides[d];
                                }
                            }
                            acc[out_idx] *= v;
                        }
                        Tensor::from_vec(acc, out_dims.as_slice(), input.device())?
                            .to_dtype(orig_dt)?
                    }
                };
                values.insert(node.output[0].clone(), output);
            }
            "STFT" => {
                let signal = get(&node.input[0])?;
                let frame_step = read_i64_scalar(get(&node.input[1])?)? as usize;
                let window = get_opt(2).transpose()?;
                let frame_length = if let Some(fl_t) = get_opt(3) {
                    read_i64_scalar(fl_t?)? as usize
                } else if let Some(w) = window {
                    w.dim(0)?
                } else {
                    bail!("STFT requires either window or frame_length input");
                };
                let onesided = get_attr_opt::<i64>(node, "onesided")?.copied().unwrap_or(1) != 0;
                if frame_step == 0 || frame_length == 0 {
                    bail!("STFT frame_step and frame_length must be > 0");
                }
                let orig_dt = signal.dtype();
                let sig_dims = signal.dims();
                let (batch, sig_len, is_complex) = match sig_dims {
                    [b, t] => (*b, *t, false),
                    [b, t, 1] => (*b, *t, false),
                    [b, t, 2] => (*b, *t, true),
                    _ => bail!("STFT unsupported signal shape {sig_dims:?}"),
                };
                let n_frames = if sig_len < frame_length {
                    0
                } else {
                    (sig_len - frame_length) / frame_step + 1
                };
                let n_bins = if onesided {
                    frame_length / 2 + 1
                } else {
                    frame_length
                };
                if n_frames == 0 {
                    let out = Tensor::zeros((batch, 0, n_bins, 2), orig_dt, signal.device())?;
                    values.insert(node.output[0].clone(), out);
                } else {
                    let win_vec: Option<Vec<f32>> = match window {
                        Some(w) => Some(w.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?),
                        None => None,
                    };
                    let sig_f32 = signal
                        .to_dtype(DType::F32)?
                        .flatten_all()?
                        .to_vec1::<f32>()?;
                    let mut x_re = Vec::with_capacity(batch * n_frames * frame_length);
                    let mut x_im = if is_complex {
                        Vec::with_capacity(batch * n_frames * frame_length)
                    } else {
                        Vec::new()
                    };
                    for bi in 0..batch {
                        for fi in 0..n_frames {
                            let start = fi * frame_step;
                            for ni in 0..frame_length {
                                let w = win_vec.as_ref().map(|wv| wv[ni]).unwrap_or(1.0);
                                if is_complex {
                                    let off = (bi * sig_len + start + ni) * 2;
                                    x_re.push(sig_f32[off] * w);
                                    x_im.push(sig_f32[off + 1] * w);
                                } else {
                                    let off = bi * sig_len + start + ni;
                                    x_re.push(sig_f32[off] * w);
                                }
                            }
                        }
                    }
                    let total_frames = batch * n_frames;
                    let mut cos_w = Vec::with_capacity(frame_length * n_bins);
                    let mut neg_sin_w = Vec::with_capacity(frame_length * n_bins);
                    let two_pi_over_n = 2.0 * std::f64::consts::PI / (frame_length as f64);
                    for ni in 0..frame_length {
                        for ki in 0..n_bins {
                            let angle = two_pi_over_n * (ki as f64) * (ni as f64);
                            cos_w.push(angle.cos() as f32);
                            neg_sin_w.push(-angle.sin() as f32);
                        }
                    }
                    let xr_t =
                        Tensor::from_vec(x_re, (total_frames, frame_length), signal.device())?;
                    let cos_t = Tensor::from_vec(cos_w, (frame_length, n_bins), signal.device())?;
                    let nsin_t =
                        Tensor::from_vec(neg_sin_w, (frame_length, n_bins), signal.device())?;
                    let (out_re, out_im) = if is_complex {
                        let xi_t =
                            Tensor::from_vec(x_im, (total_frames, frame_length), signal.device())?;
                        // (xr + i xi)(cos - i sin) = (xr*cos + xi*sin) + i (xi*cos - xr*sin)
                        let re = (xr_t.matmul(&cos_t)? - xi_t.matmul(&nsin_t)?)?;
                        let im = (xr_t.matmul(&nsin_t)? + xi_t.matmul(&cos_t)?)?;
                        (re, im)
                    } else {
                        (xr_t.matmul(&cos_t)?, xr_t.matmul(&nsin_t)?)
                    };
                    let stacked = Tensor::stack(
                        &[
                            out_re.reshape((batch, n_frames, n_bins))?,
                            out_im.reshape((batch, n_frames, n_bins))?,
                        ],
                        3,
                    )?
                    .to_dtype(orig_dt)?;
                    values.insert(node.output[0].clone(), stacked);
                }
            }
            // https://github.com/onnx/onnx/blob/main/docs/Operators.md#Constant
            "Constant" => {
                let value = match node.attribute.iter().find(|attr| attr.name == "value") {
                    None => {
                        // TODO: support sparse_value etc.
                        bail!("cannot find 'value' attr in 'Constant' for {}", node.name)
                    }
                    Some(value) => value,
                };
                let output = match value.r#type() {
                    AttributeType::Tensor => {
                        let t = value.t.as_ref().unwrap();
                        if let Some(qt) = crate::quantized::RawQuantTensor::from_proto(t)? {
                            let placeholder = qt.placeholder_tensor()?;
                            quant_tensors.insert(node.output[0].clone(), qt);
                            placeholder
                        } else {
                            get_tensor(t, &node.name)?
                        }
                    }
                    rtype => bail!("unsupported 'value' type {rtype:?} for {}", node.name),
                };

                values.insert(node.output[0].clone(), output);
            }
            // https://github.com/onnx/onnx/blob/main/docs/Operators.md#Cast
            "Cast" => {
                let dt: i64 = *get_attr(node, "to")?;
                let dtype = match DataType::try_from(dt as i32) {
                    Ok(DataType::Int32) => DType::I64,
                    Ok(dt) => match dtype(dt) {
                        Some(dt) => dt,
                        None => {
                            bail!("unsupported 'to' value {dt:?} for cast {}", node.name)
                        }
                    },
                    Err(_) => {
                        bail!("unsupported 'to' value {dt:?} for cast {}", node.name)
                    }
                };
                let output = if let Some(qt) = quant_tensors.get(&node.input[0]) {
                    qt.to_f32_tensor(&Device::Cpu)?.to_dtype(dtype)?
                } else {
                    get(&node.input[0])?.to_dtype(dtype)?
                };
                values.insert(node.output[0].clone(), output);
            }
            // https://github.com/onnx/onnx/blob/main/docs/Operators.md#CumSum
            "CumSum" => {
                let exclusive = get_attr_opt::<i64>(node, "exclusive")?
                    .copied()
                    .unwrap_or(0);
                let reverse = get_attr_opt::<i64>(node, "reverse")?.copied().unwrap_or(0);
                let input = get(&node.input[0])?;
                let raw_axis = read_i64_scalar(get(&node.input[1])?)?;
                let axis = input.normalize_axis(raw_axis)?;
                let output = input.cumsum_with_options(axis, exclusive != 0, reverse != 0)?;
                values.insert(node.output[0].clone(), output);
            }
            //  https://github.com/onnx/onnx/blob/main/docs/Operators.md#flatten
            "Flatten" => {
                let axis = get_attr_opt::<i64>(node, "axis")?.copied().unwrap_or(1) as usize;
                let input = get(&node.input[0])?;
                let first_part: usize = input.shape().dims().iter().take(axis).product();
                let end_index = input.shape().dims().iter().product::<usize>();
                let new_shape = (first_part, end_index / first_part);
                let output = input.reshape(new_shape)?;
                values.insert(node.output[0].clone(), output);
            }
            // https://github.com/onnx/onnx/blob/main/docs/Operators.md#identity
            //
            // Reads the EDGE, not the tensor on it: `Identity` is defined over every
            // ONNX type, and a real skl2onnx export of a classifier fitted on string
            // labels puts one on a `tensor(string)` — that graph is unevaluable if
            // this operator insists on numbers.
            "Identity" => {
                let input = edge(&node.input[0])?;
                values.insert(node.output[0].clone(), input.clone());
            }
            // https://github.com/onnx/onnx/blob/main/docs/Operators.md#if
            "If" => {
                // protobuf encodes boolean false as 0 and true as 1
                let cond = to_scalar_flexible::<u8>(&get(&node.input[0])?.get(0)?)?;
                let attr_name = if cond != 0 {
                    "then_branch"
                } else {
                    "else_branch"
                };
                let sub_graph = get_attr::<GraphProto>(node, attr_name)?;
                if sub_graph.output.len() != node.output.len() {
                    bail!(
                        "If node {:?} is malformed: branch outputs ({}) don't match node outputs ({})",
                        node.name,
                        sub_graph.output.len(),
                        node.output.len()
                    );
                }
                let branch_out = simple_eval_(sub_graph, values)?;
                for (i, out) in node.output.iter().enumerate() {
                    values.insert(
                        out.clone(),
                        branch_out.get(&sub_graph.output[i].name).unwrap().clone(),
                    );
                }
            }
            // https://github.com/onnx/onnx/blob/main/docs/Operators.md#pad
            "Pad" => {
                let mode = get_attr_opt(node, "mode")?.unwrap_or("constant");
                let data = get(&node.input[0])?;
                let pads = get(&node.input[1])?;
                let const_val = get_opt(2).transpose()?.cloned();
                let axes_t = get_opt(3).transpose()?;

                if pads.rank() != 1 {
                    bail!("Pad expects 'pads' input to be 1D vector: {pads:?}");
                }
                let raw_pads = read_i64_vec(pads)?;
                let (pads_pre, pads_post) = if let Some(ax_t) = axes_t {
                    let axes = normalize_axes(&read_i64_vec(ax_t)?, data.rank())?;
                    if raw_pads.len() != 2 * axes.len() {
                        bail!(
                            "Pad 'pads' len {} != 2 * axes len {}",
                            raw_pads.len(),
                            axes.len()
                        );
                    }
                    let mut pre = vec![0i64; data.rank()];
                    let mut post = vec![0i64; data.rank()];
                    for (j, &ax) in axes.iter().enumerate() {
                        pre[ax] = raw_pads[j];
                        post[ax] = raw_pads[axes.len() + j];
                    }
                    (pre, post)
                } else {
                    if raw_pads.len() != 2 * data.rank() {
                        bail!(
                            "Pad expects 'pads' input len to be 2 * rank of 'data' input: pads: {}, data rank: {}",
                            pads,
                            data.rank()
                        );
                    }
                    let (a, b) = raw_pads.split_at(raw_pads.len() / 2);
                    (a.to_vec(), b.to_vec())
                };

                match mode {
                    "constant" => {
                        let fill_f64 = match const_val {
                            Some(ref cv) => to_scalar_flexible::<f64>(&cv.to_dtype(DType::F64)?)?,
                            None => 0.0,
                        };
                        let mut out = data.clone();
                        for i in (0..data.rank()).rev() {
                            let pre = pads_pre[i];
                            let post = pads_post[i];
                            if pre == 0 && post == 0 {
                                continue;
                            }
                            if pre < 0 || post < 0 {
                                let dim = out.dim(i)?;
                                let start = (-pre).max(0) as usize;
                                let end = (dim as i64 + post).max(start as i64) as usize;
                                out = out.narrow(i, start, end - start)?;
                            }
                            let pre_u = pre.max(0) as usize;
                            let post_u = post.max(0) as usize;
                            if pre_u == 0 && post_u == 0 {
                                continue;
                            }
                            if fill_f64 == 0.0 {
                                out = out.pad_with_zeros(i, pre_u, post_u)?;
                            } else {
                                let mut parts = Vec::with_capacity(3);
                                let mut dims = out.dims().to_vec();
                                if pre_u > 0 {
                                    dims[i] = pre_u;
                                    parts.push(
                                        Tensor::full(fill_f64, dims.as_slice(), out.device())?
                                            .to_dtype(out.dtype())?,
                                    );
                                }
                                parts.push(out.clone());
                                if post_u > 0 {
                                    dims[i] = post_u;
                                    parts.push(
                                        Tensor::full(fill_f64, dims.as_slice(), out.device())?
                                            .to_dtype(out.dtype())?,
                                    );
                                }
                                let refs: Vec<&Tensor> = parts.iter().collect();
                                out = Tensor::cat(&refs, i)?;
                            }
                        }
                        values.insert(node.output[0].clone(), out);
                    }
                    "reflect" => {
                        let mut out = data.clone();
                        for (i, &dim) in data.dims().iter().enumerate().rev() {
                            if pads_pre[i] == 0 && pads_post[i] == 0 {
                                continue;
                            }
                            fn zigzag(min: i64, max: i64) -> impl Iterator<Item = i64> {
                                std::iter::repeat((min..max).chain((min + 1..=max).rev())).flatten()
                            }
                            let idx = if dim > 1 {
                                let cycle_len = dim * 2 - 2;
                                let skip = cycle_len - ((pads_pre[i] as usize) % cycle_len);
                                let idx = zigzag(0, (dim - 1) as i64)
                                    .skip(skip)
                                    .take((pads_pre[i] as usize) + dim + (pads_post[i] as usize));
                                Tensor::from_iter(idx, out.device())?
                            } else {
                                Tensor::full(0i64, (dim,), out.device())?
                            };

                            out = out.index_select(&idx, i)?;
                        }

                        values.insert(node.output[0].clone(), out);
                    }
                    "edge" => {
                        let mut out = data.clone();
                        for (i, &dim) in data.dims().iter().enumerate().rev() {
                            let pre = pads_pre[i].max(0) as usize;
                            let post = pads_post[i].max(0) as usize;
                            if pre == 0 && post == 0 {
                                continue;
                            }
                            let mut idx = Vec::with_capacity(pre + dim + post);
                            idx.extend(std::iter::repeat_n(0i64, pre));
                            idx.extend(0..dim as i64);
                            idx.extend(std::iter::repeat_n((dim.saturating_sub(1)) as i64, post));
                            let idx_t = Tensor::from_vec(idx, (pre + dim + post,), out.device())?;
                            out = out.index_select(&idx_t, i)?;
                        }
                        values.insert(node.output[0].clone(), out);
                    }
                    _ => bail!(
                        "unsupported 'mode' value {mode:?} for Pad node {:?}",
                        node.name
                    ),
                }
            }
            // https://github.com/onnx/onnx/blob/main/docs/Operators.md#slice
            "Slice" => {
                let data = get(&node.input[0])?;
                let starts = get(&node.input[1])?;
                let ends = get(&node.input[2])?;
                let default_axes;
                let default_steps;
                let axes: &Tensor;
                let steps: &Tensor;
                // If axes are omitted, they are set to [0, ..., r-1]. If steps are omitted,
                // they are set to [1, ..., 1] of length len(starts)
                match node.input.len() {
                    3 => {
                        let len = starts.dims()[0];
                        default_axes = Some(Tensor::arange(0, len as i64, starts.device())?);
                        axes = default_axes.as_ref().unwrap();
                        default_steps = Some(Tensor::ones((len,), DType::I64, starts.device())?);
                        steps = default_steps.as_ref().unwrap();
                    }
                    4 => {
                        let len = starts.dims()[0];
                        axes = get(&node.input[3])?;
                        default_steps = Some(Tensor::ones((len,), DType::I64, starts.device())?);
                        steps = default_steps.as_ref().unwrap();
                    }
                    5 => {
                        steps = get(&node.input[4])?;
                        axes = get(&node.input[3])?;
                    }
                    _ => bail!(
                        "Slice node is invalid, expected 3-5 inputs, got {}: {:?}",
                        node.input.len(),
                        node
                    ),
                }

                let mut out = data.clone();
                for (i, axis) in axes.to_vec1::<i64>()?.into_iter().enumerate() {
                    // All negative elements of axes are made non-negative by
                    // adding r to them, where r = rank(input).
                    let axis = if axis < 0 {
                        axis + data.rank() as i64
                    } else {
                        axis
                    } as usize;

                    let data_dim = data.dims()[axis] as i64;
                    let mut s = to_scalar_flexible::<i64>(&starts.get(i)?)?;
                    let mut e = to_scalar_flexible::<i64>(&ends.get(i)?)?;
                    // All negative values in starts[i] and ends[i] have
                    // dims[axes[i]] added to them, where dims are the
                    // dimensions of input.
                    if s < 0 {
                        s += data_dim;
                    }
                    if e < 0 {
                        e += data_dim;
                    }

                    let p = to_scalar_flexible::<i64>(&steps.get(i)?)?;
                    // starts[i] is clamped into the range [0, dims[axes[i]]]
                    // for positive stepping and [0, dims[axes[i]]-1] for
                    // negative stepping.
                    // for positive stepping ends[axes[i]] is clamped to
                    // [0, dims[axes[i]]], while for negative stepping it is
                    // clamped to [-1, dims[axes[i]]-1].
                    if p >= 0 {
                        s = s.clamp(0, data_dim);
                        e = e.clamp(0, data_dim);
                    } else {
                        s = s.clamp(0, data_dim - 1);
                        e = e.clamp(-1, data_dim - 1);
                    }

                    let indexes = Tensor::arange_step(s, e, p, data.device())?;
                    out = out.contiguous()?.index_select(&indexes, axis)?
                }
                values.insert(node.output[0].clone(), out);
            }
            // https://onnx.ai/onnx/operators/onnx__ReduceMax.html#reducemax
            "ReduceMax" => {
                let input = get(&node.input[0])?;
                let axes = get_opt(1);
                let keepdims = get_attr_opt::<i64>(node, "keepdims")?.copied().unwrap_or(1) == 1;

                let axes = if let Some(Ok(axes)) = axes {
                    // Satisfies version 18+
                    read_i64_vec(axes).ok()
                } else if let Ok(Some(axes)) = get_attr_opt::<[i64]>(node, "axes") {
                    // Backward compatibility with version 13 and below
                    Some(axes.to_vec())
                } else {
                    None
                };

                let axes = if let Some(axes) = axes {
                    let rank = input.rank();
                    let mut axes_set = HashSet::new();

                    let mut axes = axes
                        .iter()
                        .map(|a| {
                            let axis = if *a < 0 {
                                (rank as i64 + *a) as usize
                            } else {
                                *a as usize
                            };

                            axes_set.insert(axis);
                            axis
                        })
                        .collect::<Vec<_>>();

                    if axes_set.len() < axes.len() {
                        bail!("Duplicate value in 'axes'");
                    }

                    if axes.len() > 1 {
                        axes.sort();
                    }

                    Some(axes)
                } else {
                    None
                };

                // TODO: Handle empty set
                // Definition:
                // "Reduction over an empty set of values yields minus infinity (if supported by the datatype) or the minimum value of the data type otherwise"
                // For now, this will throw an error
                if input.elem_count() == 0 {
                    bail!("reduction over zero-size tensor not supported");
                }

                let output = if let Some(axes) = axes {
                    let mut result = input.clone();
                    for &axis in axes.iter().rev() {
                        result = if keepdims {
                            result.max_keepdim(axis)?
                        } else {
                            result.max(axis)?
                        }
                    }

                    result
                } else {
                    // If `axes` is empty and `noop_with_empty_axes` is set to `true (1)`
                    // ""input tensor will not be reduced,and the output tensor would be equivalent to input tensor.""
                    if get_attr_opt::<i64>(node, "noop_with_empty_axes")?.copied() == Some(1) {
                        input.clone()
                    } else {
                        let mut result = input.flatten_all()?;
                        if keepdims {
                            result = result.max_keepdim(0)?;
                            // If keepdims is true, reshape to match input dimensions
                            let shape = vec![1; input.rank()];
                            result.reshape(shape)?
                        } else {
                            result.max(0)?
                        }
                    }
                };

                values.insert(node.output[0].clone(), output);
            }
            // https://onnx.ai/onnx/operators/onnx__ReduceMean.html#reducemean
            "ReduceMean" => {
                let input = get(&node.input[0])?;
                let axes_t = get_opt(1);
                let keepdims = get_attr_opt::<i64>(node, "keepdims")?.copied().unwrap_or(1) == 1;
                let noop_with_empty_axes = get_attr_opt::<i64>(node, "noop_with_empty_axes")?
                    .copied()
                    .unwrap_or(0);

                let axes = resolve_reduce_axes(node, axes_t, input.rank(), noop_with_empty_axes)?;

                let output = if axes.is_empty() {
                    input.clone()
                } else if input.dtype().is_int() {
                    let count: usize = axes.iter().map(|&a| input.dims()[a]).product();
                    let summed = if keepdims {
                        input.sum_keepdim(axes)?
                    } else {
                        input.sum(axes)?
                    };
                    let shape = summed.shape().clone();
                    let dev = summed.device().clone();
                    let orig_dtype = input.dtype();
                    let count_i64 = count.max(1) as i64;
                    let vals = read_i64_vec(&summed.flatten_all()?)?;
                    let means: Vec<i64> = vals.into_iter().map(|v| v / count_i64).collect();
                    Tensor::from_vec(means, shape, &dev)?.to_dtype(orig_dtype)?
                } else if keepdims {
                    input.mean_keepdim(axes)?
                } else {
                    input.mean(axes)?
                };
                values.insert(node.output[0].clone(), output);
            }
            // https://onnx.ai/onnx/operators/onnx__ReduceMin.html#reducemin
            "ReduceMin" => {
                let input = get(&node.input[0])?;
                let axes = get_opt(1);
                let keepdims = get_attr_opt::<i64>(node, "keepdims")?.copied().unwrap_or(1) == 1;

                let axes = if let Some(Ok(axes)) = axes {
                    // Satisfies version 18+
                    read_i64_vec(axes).ok()
                } else if let Ok(Some(axes)) = get_attr_opt::<[i64]>(node, "axes") {
                    // Backward compatibility with version 13 and below
                    Some(axes.to_vec())
                } else {
                    None
                };

                let axes = if let Some(axes) = axes {
                    let rank = input.rank();
                    let mut axes_set = HashSet::new();

                    let mut axes = axes
                        .iter()
                        .map(|a| {
                            let axis = if *a < 0 {
                                (rank as i64 + *a) as usize
                            } else {
                                *a as usize
                            };

                            axes_set.insert(axis);
                            axis
                        })
                        .collect::<Vec<_>>();

                    if axes_set.len() < axes.len() {
                        bail!("Duplicate value in 'axes'");
                    }

                    if axes.len() > 1 {
                        axes.sort();
                    }

                    Some(axes)
                } else {
                    None
                };

                // TODO: Handle empty set
                // Definition:
                // "Reduction over an empty set of values yields positive infinity (if supported by the datatype) or the max value of the data type otherwise"
                // For now, this will throw an error
                if input.elem_count() == 0 {
                    bail!("reduction over zero-size tensor not supported");
                }

                let output = if let Some(axes) = axes {
                    let mut result = input.clone();
                    for &axis in axes.iter().rev() {
                        result = if keepdims {
                            result.min_keepdim(axis)?
                        } else {
                            result.min(axis)?
                        }
                    }

                    result
                } else {
                    // If `axes` is empty and `noop_with_empty_axes` is set to `true (1)`
                    // ""input tensor will not be reduced,and the output tensor would be equivalent to input tensor.""
                    if get_attr_opt::<i64>(node, "noop_with_empty_axes")?.copied() == Some(1) {
                        input.clone()
                    } else {
                        let mut result = input.flatten_all()?;
                        if keepdims {
                            result = result.min_keepdim(0)?;
                            // If keepdims is true, reshape to match input dimensions
                            let shape = vec![1; input.rank()];
                            result.reshape(shape)?
                        } else {
                            result.min(0)?
                        }
                    }
                };

                values.insert(node.output[0].clone(), output);
            }
            //https://github.com/onnx/onnx/blob/main/docs/Operators.md#Split
            // Version 18 impl
            "Split" => {
                let input_tensor = get(&node.input[0])?;
                let axis = get_attr_opt::<i64>(node, "axis")?.copied().unwrap_or(0);
                let axis = input_tensor.normalize_axis(axis)?;

                // Determine split sizes
                let splits = if node.input.len() > 1 {
                    // If the split tensor is provided, use it to determine sizes
                    let split_tensor = get(&node.input[1])?.to_vec1::<i64>()?;
                    split_tensor.iter().map(|&x| x as usize).collect::<Vec<_>>()
                } else {
                    let num_outputs = if let Some(&num_outputs_attrib) =
                        get_attr_opt::<i64>(node, "num_outputs")?
                    {
                        num_outputs_attrib as usize
                    } else {
                        node.output.len()
                    };

                    let input_dim = input_tensor.dim(axis)?;

                    let mut split_sizes =
                        vec![input_dim / num_outputs as usize; num_outputs as usize];
                    let remainder = input_dim % num_outputs as usize;
                    if remainder > 0 {
                        // If there's a remainder, add it to the last split size
                        split_sizes[num_outputs as usize - 1] += remainder;
                    }

                    split_sizes
                };

                // Perform the split operation
                let mut outputs = vec![];
                let mut start = 0;
                for &size in &splits {
                    let end = start + size;
                    let slice = input_tensor.narrow(axis, start, size)?;
                    outputs.push(slice);
                    start = end;
                }

                // Insert the split outputs into the values map
                for (output, slice) in node.output.iter().zip(outputs) {
                    values.insert(output.clone(), slice);
                }
            }
            //https://github.com/onnx/onnx/blob/main/docs/Operators.md#Expand
            // Version 13 impl
            "Expand" => {
                // unlike broadcast_to, expand allows for the output shape to
                // be different from the specified shape.
                let input_tensor = get(&node.input[0])?;
                let input_shape = get(&node.input[1])?;

                // Check that the shape tensor is 1D
                if input_shape.rank() != 1 {
                    bail!(
                        "Expand expects 'shape' input to be 1D tensor: {:?}",
                        input_shape
                    );
                }
                let input_tensor_dims = input_tensor.dims();
                let input_shape_dims = input_shape
                    .to_vec1::<i64>()?
                    .into_iter()
                    .map(|x| x as usize)
                    .collect::<Vec<_>>();

                let target_shape = broadcast_shape(input_tensor_dims, input_shape_dims.as_slice())?;

                let expanded_tensor = input_tensor.broadcast_as(target_shape)?;

                values.insert(node.output[0].clone(), expanded_tensor);
            }
            // https://github.com/onnx/onnx/blob/main/docs/Operators.md#Tile
            "Tile" => {
                let input = get(&node.input[0])?;
                let repeats = get(&node.input[1])?.to_vec1::<i64>()?;

                let mut result = input.clone();
                for (dim, &repeat) in repeats.iter().enumerate() {
                    if repeat > 1 {
                        let repeat = repeat as usize;
                        let tensors: Vec<_> = (0..repeat).map(|_| result.clone()).collect();
                        result = Tensor::cat(&tensors, dim)?;
                    }
                }
                values.insert(node.output[0].clone(), result);
            }
            //https://github.com/onnx/onnx/blob/main/docs/Operators.md#ReduceSum
            // Version 13+ (and opset <=11 `axes` attribute fallback)
            "ReduceSum" => {
                let input = get(&node.input[0])?;
                let axes_t = get_opt(1);
                let keepdims = get_attr_opt::<i64>(node, "keepdims")?.copied().unwrap_or(1);
                let noop_with_empty_axes = get_attr_opt::<i64>(node, "noop_with_empty_axes")?
                    .copied()
                    .unwrap_or(0);

                let axes = resolve_reduce_axes(node, axes_t, input.rank(), noop_with_empty_axes)?;

                let output = if axes.is_empty() {
                    input.clone()
                } else if keepdims == 1 {
                    input.sum_keepdim(axes)?
                } else {
                    input.sum(axes)?
                };

                values.insert(node.output[0].clone(), output);
            }
            // https://github.com/onnx/onnx/blob/main/docs/Operators.md#ReduceL2
            // Version 18 impl
            "ReduceL2" => {
                let input = get(&node.input[0])?;
                let axes_t = get_opt(1);
                let keepdims = get_attr_opt::<i64>(node, "keepdims")?.copied().unwrap_or(1);
                let noop_with_empty_axes = get_attr_opt::<i64>(node, "noop_with_empty_axes")?
                    .copied()
                    .unwrap_or(0);

                let input_sq = input.sqr()?;
                let axes =
                    resolve_reduce_axes(node, axes_t, input_sq.rank(), noop_with_empty_axes)?;

                let output = if axes.is_empty() {
                    input_sq.sqrt()?
                } else if keepdims == 1 {
                    input_sq.sum_keepdim(axes)?.sqrt()?
                } else {
                    input_sq.sum(axes)?.sqrt()?
                };

                values.insert(node.output[0].clone(), output);
            }
            random_type @ ("RandomUniform" | "RandomNormal") => {
                let dt: i64 = get_attr_opt(node, "dtype")?.copied().unwrap_or(1); // 1 is float
                                                                                  // type by
                                                                                  // default
                let dtype = match DataType::try_from(dt as i32) {
                    Ok(dt) => match dtype(dt) {
                        Some(DType::U8 | DType::U32 | DType::I64) => {
                            bail!(
                                "unsupported 'dtype' value {dt:?}, only floats are allowed, for {random_type} {}",
                                node.name
                            )
                        }
                        Some(dt) => dt,
                        None => {
                            bail!(
                                "unsupported 'dtype' value {dt:?} for {random_type} {}",
                                node.name
                            )
                        }
                    },
                    Err(_) => {
                        bail!(
                            "unsupported 'dtype' value {dt:?} for {random_type} {}",
                            node.name
                        )
                    }
                };
                let seed: Option<f32> = get_attr_opt(node, "seed")?.copied();
                if seed.is_some() {
                    bail!("seed for {random_type} is currently not supported")
                };
                let shape: Vec<usize> = get_attr::<[i64]>(node, "shape")?
                    .iter()
                    .map(|x| *x as usize)
                    .collect();
                let output = if random_type == "RandomUniform" {
                    let low: f32 = get_attr_opt(node, "low")?.copied().unwrap_or(0.0);
                    let high: f32 = get_attr_opt(node, "high")?.copied().unwrap_or(1.0);
                    Tensor::rand(low, high, shape, &Device::Cpu)?.to_dtype(dtype)?
                } else {
                    let mean: f32 = get_attr_opt(node, "mean")?.copied().unwrap_or(0.0);
                    let scale: f32 = get_attr_opt(node, "scale")?.copied().unwrap_or(1.0);
                    Tensor::randn(mean, scale, shape, &Device::Cpu)?.to_dtype(dtype)?
                };
                values.insert(node.output[0].clone(), output);
            }
            "ArgMin" => {
                let input = get(&node.input[0])?;
                let axis_i64: i64 = get_attr_opt(node, "axis")?.copied().unwrap_or(0);
                let rank_i64: i64 = input.rank().try_into().unwrap();
                if axis_i64 < -rank_i64 || axis_i64 >= rank_i64 {
                    bail!(
                        "axis ({}) out of accepted range [-rank, rank-1] which was [{}, {}]",
                        axis_i64,
                        -rank_i64,
                        rank_i64 - 1
                    )
                }
                let axis = input.normalize_axis(axis_i64)?;
                let keepdims: i64 = get_attr_opt(node, "keepdims")?.copied().unwrap_or(1);
                let select_last_index: i64 = get_attr_opt(node, "select_last_index")?
                    .copied()
                    .unwrap_or(0);
                if select_last_index == 1 {
                    bail!("select_last_index for ArgMin is currently not supported")
                }
                let output = if keepdims == 1 {
                    input.argmin_keepdim(axis)?
                } else {
                    input.argmin(axis)?
                }
                .to_dtype(DType::I64)?;
                values.insert(node.output[0].clone(), output);
            }
            "ArgMax" => {
                let input = get(&node.input[0])?;
                let axis_i64: i64 = get_attr_opt(node, "axis")?.copied().unwrap_or(0);
                let rank_i64: i64 = input.rank().try_into().unwrap();
                if axis_i64 < -rank_i64 || axis_i64 >= rank_i64 {
                    bail!(
                        "axis ({}) out of accepted range [-rank, rank-1] which was [{}, {}]",
                        axis_i64,
                        -rank_i64,
                        rank_i64 - 1
                    )
                }
                let axis = input.normalize_axis(axis_i64)?;
                let keepdims: i64 = get_attr_opt(node, "keepdims")?.copied().unwrap_or(1);
                let select_last_index: i64 = get_attr_opt(node, "select_last_index")?
                    .copied()
                    .unwrap_or(0);
                if select_last_index == 1 {
                    bail!("select_last_index for ArgMin is currently not supported")
                }
                let output = if keepdims == 1 {
                    input.argmax_keepdim(axis)?
                } else {
                    input.argmax(axis)?
                }
                .to_dtype(DType::I64)?;
                values.insert(node.output[0].clone(), output);
            }
            "LeakyRelu" => {
                let input = get(&node.input[0])?;
                let dt = input.dtype();
                match dt {
                    DType::U8
                    | DType::U32
                    | DType::I64
                    | DType::I32
                    | DType::I16
                    | DType::F6E2M3
                    | DType::F6E3M2
                    | DType::F4
                    | DType::F8E8M0 => {
                        bail!(
                            "unsupported dtype {}, only float types are allowed for LeakyRelu",
                            dt.as_str()
                        )
                    }
                    DType::BF16 | DType::F16 | DType::F32 | DType::F64 | DType::F8E4M3 => {}
                    dt => bail!("unsupported dtype {dt:?} for LeakyRelu"),
                }
                let alpha = get_attr_opt::<f32>(node, "alpha")?.copied().unwrap_or(0.01);
                let output = hanzo_nn::ops::leaky_relu(input, alpha.into())?;
                values.insert(node.output[0].clone(), output);
            }
            // https://github.com/onnx/onnx/blob/main/docs/Operators.md#Gemm
            "Gemm" => {
                let a = get(&node.input[0])?;
                let b = get(&node.input[1])?;
                let c = get(&node.input[2])?;

                let alpha = get_attr_opt::<f32>(node, "alpha")?.copied().unwrap_or(1.0);
                let beta = get_attr_opt::<f32>(node, "beta")?.copied().unwrap_or(1.0);

                let alpha = Tensor::full(alpha, a.shape(), &Device::Cpu)?;
                let beta = Tensor::full(beta, c.shape(), &Device::Cpu)?;

                let trans_a = get_attr_opt::<i64>(node, "transA")?.copied().unwrap_or(0);
                let trans_b = get_attr_opt::<i64>(node, "transB")?.copied().unwrap_or(0);

                let a = if trans_a == 0 { a.clone() } else { a.t()? };
                let b = if trans_b == 0 { b.clone() } else { b.t()? };

                let output = a
                    .broadcast_mul(&alpha)?
                    .broadcast_matmul(&b)?
                    .broadcast_add(&c.broadcast_mul(&beta)?)?;
                values.insert(node.output[0].clone(), output);
            }
            "LSTM" => {
                let direction = get_attr_opt(node, "direction")?.unwrap_or("forward");
                if direction != "forward" {
                    bail!("LSTM currently only supports direction == \"forward\"");
                }
                let num_directions = if direction == "bidirectional" { 2 } else { 1 };
                let hidden_size: i64 = get_attr(node, "hidden_size").copied()?;
                let input_forget = get_attr_opt(node, "input_forget")?.copied().unwrap_or(0);
                if input_forget != 0 {
                    bail!("LSTM currently only supports input_forget == 0");
                }
                let activations_default = vec![
                    "Sigmoid".to_string(),
                    "Tanh".to_string(),
                    "Tanh".to_string(),
                ];
                let activations = get_attr_opt_owned::<Vec<String>>(node, "activations")?
                    .unwrap_or(activations_default.clone());
                if activations != activations_default {
                    bail!("LSTM currently only supports default activations ({activations_default:?})");
                }
                // activation_alpha and activation_beta don't apply to (Sigmoid, Tanh, Tanh) so ignoring them is okay
                if get_attr_opt::<f32>(node, "clip")?.is_some() {
                    bail!("LSTM does not currently support clip attribute");
                }

                // The shape format of inputs X, initial_h and outputs Y, Y_h.
                // If 0, the following shapes are expected:
                //     X.shape = [seq_length, batch_size, input_size],
                //     Y.shape = [seq_length, num_directions, batch_size, hidden_size],
                //     initial_h.shape = Y_h.shape = [num_directions, batch_size, hidden_size].
                // If 1, the following shapes are expected:
                //     X.shape = [batch_size, seq_length, input_size],
                //     Y.shape = [batch_size, seq_length, num_directions, hidden_size],
                //     initial_h.shape = Y_h.shape = [batch_size, num_directions, hidden_size].
                let layout = get_attr_opt(node, "layout")?.copied().unwrap_or(0);
                if layout != 0 {
                    bail!("LSTM currently only supports layout == 0");
                }

                // The input sequences packed (and potentially padded) into one 3-D tensor
                // with the shape of `[seq_length, batch_size, input_size]`.
                let x = get(&node.input[0])?;
                // XXX: depends on layout
                let (seq_length, batch_size, input_size) = x.dims3()?;
                // The weight tensor for the gates.
                // Concatenation of `W[iofc]` and `WB[iofc]` (if bidirectional) along dimension 0.
                // The tensor has shape `[num_directions, 4*hidden_size, input_size]`.
                let w = get(&node.input[1])?;
                // The recurrence weight tensor.
                // Concatenation of `R[iofc]` and `RB[iofc]` (if bidirectional) along dimension 0.
                // This tensor has shape `[num_directions, 4*hidden_size, hidden_size]`.
                let r = get(&node.input[2])?;

                // The bias tensor for input gate.
                // Concatenation of `[Wb[iofc], Rb[iofc]]`, and `[WBb[iofc], RBb[iofc]]` (if bidirectional) along dimension 0.
                // This tensor has shape `[num_directions, 8*hidden_size]`.
                // Optional: If not specified - assumed to be 0.
                let b_default: Tensor;
                let b = match get_opt(3) {
                    Some(n) => n?,
                    None => {
                        b_default = Tensor::zeros(
                            (num_directions, 8 * hidden_size as usize),
                            DType::F32,
                            x.device(),
                        )?;
                        &b_default
                    }
                };

                // Optional tensor specifying lengths of the sequences in a batch.
                // If not specified - assumed all sequences in the batch to have length `seq_length`.
                // It has shape `[batch_size]`.
                let seq_lens_default: Tensor;
                let seq_lens = match get_opt(4) {
                    Some(n) => n?,
                    None => {
                        seq_lens_default =
                            Tensor::full(seq_length as i64, (batch_size,), x.device())?;
                        &seq_lens_default
                    }
                };
                let seq_lens_is_default =
                    (seq_lens.to_vec1::<i64>()?.iter()).all(|e| *e as usize == seq_length);
                if !seq_lens_is_default {
                    bail!("LSTM currently only supports default value of seq_lens");
                }

                // Optional initial value of the hidden. If not specified - assumed to be 0.
                // It has shape `[num_directions, batch_size, hidden_size]`.
                let initial_h_default: Tensor;
                let initial_h = match get_opt(5) {
                    Some(n) => n?,
                    _ => {
                        initial_h_default = Tensor::zeros(
                            (num_directions, batch_size, hidden_size as usize),
                            DType::F32,
                            x.device(),
                        )?;
                        &initial_h_default
                    }
                };

                // Optional initial value of the cell.
                // If not specified - assumed to be 0.
                // It has shape `[num_directions, batch_size, hidden_size]`.
                let initial_c_default: Tensor;
                let initial_c = match node.input.get(6) {
                    Some(n) if !n.is_empty() => get(n)?,
                    _ => {
                        initial_c_default = Tensor::zeros(
                            (num_directions, batch_size, hidden_size as usize),
                            DType::F32,
                            x.device(),
                        )?;
                        &initial_c_default
                    }
                };

                // The weight tensor for peepholes.
                // Concatenation of `P[iof]` and `PB[iof]` (if bidirectional) along dimension 0.
                // It has shape `[num_directions, 3*hidde_size]`. Optional: If not specified - assumed to be 0.
                let p_default = Tensor::zeros(
                    (num_directions, 3 * hidden_size as usize),
                    DType::F32,
                    x.device(),
                )?;
                let p = get_opt(7).unwrap_or(Ok(&p_default))?;
                let p_is_zeros = (p.to_vec2::<f32>()?.iter()).all(|v| v.iter().all(|e| *e == 0.0));
                if !p_is_zeros {
                    bail!(
                        "LSTM currently only supports default value of p (a Tensor of all zeroes)"
                    );
                }

                // these all have [num_directions, ...] shapes
                let w = w.get(0)?; // w[iofc] has shape [4*hidden_size, input_size]
                let r = r.get(0)?; // r[iofc] has shape [4*hidden_size, hidden_size]
                let b = b.get(0)?; // concat of [wb[iofc],rb[iofc]] has shape [8*hidden_size]
                let idx_wb = Tensor::arange(0, 4 * hidden_size, x.device())?;
                let idx_rb = Tensor::arange(4 * hidden_size, 8 * hidden_size, x.device())?;
                let wb = b.index_select(&idx_wb, 0)?;
                let rb = b.index_select(&idx_rb, 0)?;
                let c = initial_c.get(0)?;
                let h = initial_h.get(0)?;

                // w, r, wb, rb are all iofc but lstm expects ifco
                // so we need to move some stuff around
                let idx_i = Tensor::arange(0, hidden_size, x.device())?;
                let idx_o = Tensor::arange(hidden_size, 2 * hidden_size, x.device())?;
                let idx_f = Tensor::arange(2 * hidden_size, 3 * hidden_size, x.device())?;
                let idx_c = Tensor::arange(3 * hidden_size, 4 * hidden_size, x.device())?;
                let idx_ifco = Tensor::cat(&[&idx_i, &idx_f, &idx_c, &idx_o], 0)?;
                let w = w.index_select(&idx_ifco, 0)?;
                let r = r.index_select(&idx_ifco, 0)?;
                let wb = wb.index_select(&idx_ifco, 0)?;
                let rb = rb.index_select(&idx_ifco, 0)?;
                let vmap = hanzo_nn::VarMap::new();
                vmap.data().lock().unwrap().extend([
                    ("weight_ih_l0".to_string(), hanzo_ml::Var::from_tensor(&w)?),
                    ("weight_hh_l0".to_string(), hanzo_ml::Var::from_tensor(&r)?),
                    ("bias_ih_l0".to_string(), hanzo_ml::Var::from_tensor(&wb)?),
                    ("bias_hh_l0".to_string(), hanzo_ml::Var::from_tensor(&rb)?),
                ]);
                use hanzo_nn::rnn::RNN as _;
                let lstm = hanzo_nn::rnn::lstm(
                    input_size,
                    hidden_size as usize,
                    hanzo_nn::rnn::LSTMConfig::default(),
                    hanzo_nn::VarBuilder::from_varmap(&vmap, w.dtype(), w.device()),
                )?;

                let mut lstm_state = hanzo_nn::rnn::LSTMState::new(h, c);
                let mut h_acc = if !node
                    .output
                    .first()
                    .map(String::as_str)
                    .unwrap_or("")
                    .is_empty()
                {
                    Some(vec![])
                } else {
                    None
                };
                for t in 0..seq_length {
                    let x = x.get(t)?;
                    lstm_state = lstm.step(&x, &lstm_state)?;
                    if let Some(h_acc) = &mut h_acc {
                        h_acc.push(lstm_state.clone());
                    }
                }

                assert_eq!(num_directions, 1, "if support for bidirectional is ever added, outputs will have to be concatenated, not simply reshaped");
                if let Some(name) = node.output.first() {
                    let h_acc = h_acc.as_ref().unwrap();
                    let h_acc = lstm.states_to_tensor(h_acc)?;
                    let h_acc = h_acc.reshape((
                        seq_length,
                        num_directions,
                        batch_size,
                        hidden_size as usize,
                    ))?;
                    values.insert(name.clone(), h_acc);
                }
                if let Some(name) = node.output.get(1) {
                    values.insert(
                        name.clone(),
                        lstm_state.h().reshape((
                            num_directions,
                            batch_size,
                            hidden_size as usize,
                        ))?,
                    );
                }
                if let Some(name) = node.output.get(2) {
                    values.insert(
                        name.clone(),
                        lstm_state.c().reshape((
                            num_directions,
                            batch_size,
                            hidden_size as usize,
                        ))?,
                    );
                }
            }
            "RNN" => {
                // activation_alpha and activation_beta don't apply to (Tanh, Tanh) so ignoring them is okay
                let activations_default = vec!["Tanh".to_string(), "Tanh".to_string()];
                let activations = get_attr_opt_owned::<Vec<String>>(node, "activations")?
                    .unwrap_or(activations_default.clone());
                let clip = get_attr_opt::<f32>(node, "clip")?.copied();
                if clip.is_some() {
                    bail!("RNN does not currently support clip attribute");
                }
                let direction = get_attr_opt(node, "direction")?.unwrap_or("forward");
                if direction != "forward" {
                    bail!("RNN currently only supports direction == \"forward\"");
                }
                let num_directions = if direction == "bidirectional" { 2 } else { 1 };
                let hidden_size: i64 = get_attr(node, "hidden_size").copied()?;

                // The shape format of inputs X, initial_h and outputs Y, Y_h.
                // If 0, the following shapes are expected:
                //    X.shape = [seq_length, batch_size, input_size],
                //    Y.shape = [seq_length, num_directions, batch_size, hidden_size],
                //    initial_h.shape = Y_h.shape = [num_directions, batch_size, hidden_size].
                // If 1, the following shapes are expected:
                //    X.shape = [batch_size, seq_length, input_size],
                //    Y.shape = [batch_size, seq_length, num_directions, hidden_size],
                //    initial_h.shape = Y_h.shape = [batch_size, num_directions, hidden_size].
                let layout = get_attr_opt(node, "layout")?.copied().unwrap_or(0);
                if layout != 0 {
                    bail!("RNN currently only supports layout == 0");
                }

                // The input sequences packed (and potentially padded) into one 3-D tensor
                // with the shape of `[seq_length, batch_size, input_size]`.
                let x = get(&node.input[0])?;
                // XXX: depends on layout
                let (seq_length, batch_size, _) = x.dims3()?;
                // The weight tensor for the input gate.
                // Concatenation of `Wi` and `WBi` (if bidirectional).
                // The tensor has shape `[num_directions, hidden_size, input_size]`.
                let w = get(&node.input[1])?;
                // The recurrence weight tensor.
                // Concatenation of `Ri` and `RBi` (if bidirectional).
                // This tensor has shape `[num_directions, hidden_size, hidden_size]`.
                let r = get(&node.input[2])?;

                // The bias tensor for input gate.
                // Concatenation of `[Wbi, Rbi]` and `[WBbi, RBbi]` (if bidirectional).
                // This tensor has shape `[num_directions, 2*hidden_size]`.
                // Optional: If not specified - assumed to be 0.
                let b_default: Tensor;
                let b = match get_opt(3) {
                    Some(n) => n?,
                    None => {
                        b_default = Tensor::zeros(
                            (num_directions, 2 * hidden_size as usize),
                            DType::F32,
                            x.device(),
                        )?;
                        &b_default
                    }
                };

                // Optional tensor specifying lengths of the sequences in a batch.
                // If not specified - assumed all sequences in the batch to have length `seq_length`.
                // It has shape `[batch_size]`.
                let seq_lens_default: Tensor;
                let seq_lens = match get_opt(4) {
                    Some(n) => n?,
                    None => {
                        seq_lens_default =
                            Tensor::full(seq_length as i64, (batch_size,), x.device())?;
                        &seq_lens_default
                    }
                };
                let seq_lens_is_default =
                    (seq_lens.to_vec1::<i64>()?.iter()).all(|e| *e as usize == seq_length);
                if !seq_lens_is_default {
                    bail!("RNN currently does not support variable-length sequences. All sequences must use the full sequence length of {}", seq_length);
                }

                // Optional initial value of the hidden. If not specified - assumed to be 0.
                // It has shape `[num_directions, batch_size, hidden_size]`.
                let initial_h_default: Tensor;
                let initial_h = match get_opt(5) {
                    Some(n) => n?,
                    _ => {
                        initial_h_default = Tensor::zeros(
                            (num_directions, batch_size, hidden_size as usize),
                            DType::F32,
                            x.device(),
                        )?;
                        &initial_h_default
                    }
                };

                fn choose_activation(activation: &str, x: &Tensor) -> Result<Tensor> {
                    match activation {
                        "Tanh" => x.tanh(),
                        _ => bail!("unsupported activation {activation}"),
                    }
                }

                // these all have [num_directions, ...] shapes
                let w = w.get(0)?;
                let r = r.get(0)?;
                let b = b.get(0)?;
                let idx_wb = Tensor::arange(0, hidden_size, x.device())?;
                let idx_rb = Tensor::arange(hidden_size, 2 * hidden_size, x.device())?;
                let wb = b.index_select(&idx_wb, 0)?;
                let rb = b.index_select(&idx_rb, 0)?;
                let mut h_t = initial_h.get(0)?;
                let mut h_list: Vec<Tensor> = vec![];
                for i in 0..seq_length {
                    let xs = x.get(i)?;
                    let h = xs
                        .matmul(&w.t()?)?
                        .add(&h_t.matmul(&r.t()?)?)?
                        .add(&wb.unsqueeze(0)?)?
                        .add(&rb.unsqueeze(0)?)?;
                    let h = choose_activation(&activations[0], &h)?;
                    h_list.push(h.to_owned());
                    h_t = h;
                }
                let h = Tensor::stack(&h_list, 0)?;
                let h =
                    h.reshape((seq_length, num_directions, batch_size, hidden_size as usize))?;
                values.insert(node.output[0].clone(), h);
                values.insert(
                    node.output[1].clone(),
                    h_t.reshape((num_directions, batch_size, hidden_size as usize))?,
                );
            }
            // https://onnx.ai/onnx/operators/onnx__Xor.html
            "Xor" => {
                // Since we don't have a `DType::Bool` yet, this ensures that we are working with `0`(False) & `1`(True)
                let a = get(&node.input[0])?.gt(0_u8)?;
                let b = get(&node.input[1])?.gt(0_u8)?;

                let out = a.broadcast_add(&b)?.eq(1_u8)?;

                values.insert(node.output[0].clone(), out);
            }
            // https://onnx.ai/onnx/operators/onnx__And.html
            "And" => {
                let a = get(&node.input[0])?.gt(0_u8)?;
                let b = get(&node.input[1])?.gt(0_u8)?;

                let out = a.broadcast_mul(&b)?;

                values.insert(node.output[0].clone(), out);
            }
            // https://onnx.ai/onnx/operators/onnx__Or.html
            "Or" => {
                let a = get(&node.input[0])?.gt(0_u8)?;
                let b = get(&node.input[1])?.gt(0_u8)?;

                let out = a.broadcast_add(&b)?.gt(0_u8)?;

                values.insert(node.output[0].clone(), out);
            }
            // https://onnx.ai/onnx/operators/onnx__Sign.html
            "Sign" => {
                let input = get(&node.input[0])?;
                let output = input.sign()?;
                values.insert(node.output[0].clone(), output);
            }
            // https://onnx.ai/onnx/operators/onnx__Selu.html
            "Selu" => {
                let input = get(&node.input[0])?;
                let alpha = get_attr_opt::<f32>(node, "alpha")?
                    .copied()
                    .unwrap_or(1.6732632);
                let gamma = get_attr_opt::<f32>(node, "gamma")?
                    .copied()
                    .unwrap_or(1.050701);
                let out = hanzo_nn::ops::selu(input, alpha as f32, gamma as f32)?;
                values.insert(node.output[0].clone(), out);
            }

            // https://onnx.ai/onnx/operators/onnx__OneHot.html
            "OneHot" => {
                let indices = get(&node.input[0])?;
                let orig_shape = get(&node.input[0])?.dims().to_vec();
                let depth_tensor = get(&node.input[1])?;
                let values_tensor = get(&node.input[2])?;

                let depth = to_scalar_flexible::<i64>(depth_tensor)? as usize;
                let values_vec = values_tensor.to_vec1::<f32>()?;
                if values_vec.len() != 2 {
                    return Err(hanzo_ml::Error::Msg(
                        "OneHot: expected 2-element values tensor".to_string(),
                    ));
                }
                let off_value = values_vec[0];
                let on_value = values_vec[1];

                let mut axis = node
                    .attribute
                    .iter()
                    .find(|attr| attr.name == "axis")
                    .map(|attr| attr.i)
                    .unwrap_or(-1);

                let rank = indices.rank();
                if axis < -((rank as i64) + 1) || axis > (rank as i64) {
                    return Err(hanzo_ml::Error::Msg(format!(
                        "OneHot: invalid axis {axis} for rank {rank}"
                    )));
                }
                if axis < 0 {
                    axis += rank as i64 + 1;
                }

                let indices = indices.flatten_all()?;
                let indices_vec = indices.to_vec1::<i64>()?;
                let mut out = vec![off_value; depth * indices.elem_count()];
                for (i, &index) in indices_vec.iter().enumerate() {
                    let idx = if index < 0 {
                        (index + depth as i64) as usize
                    } else {
                        index as usize
                    };
                    if idx >= depth {
                        continue;
                    }
                    out[i * depth + idx] = on_value;
                }

                let mut target_shape = orig_shape;
                target_shape.push(depth);
                let output = Tensor::from_vec(out, target_shape, indices.device())?;

                let final_output = if axis as usize == output.rank() - 1 {
                    output
                } else {
                    fn move_axis_to(rank: usize, from: usize, to: usize) -> Vec<usize> {
                        let mut dims: Vec<usize> = (0..rank).collect();
                        let axis = dims.remove(from);
                        dims.insert(to, axis);
                        dims
                    }

                    let perm = move_axis_to(output.rank(), output.rank() - 1, axis as usize);
                    output.permute(&*perm)?
                };
                values.insert(node.output[0].clone(), final_output);
            }
            "HardSwish" => {
                let input = get(&node.input[0])?;
                let hard_sigmoid = hanzo_nn::ops::hard_sigmoid(input)?;
                let output = input * hard_sigmoid;
                values.insert(node.output[0].clone(), output?);
            }
            "Resize" => {
                let input = get(&node.input[0])?;

                let scales = if node.input.len() > 2 && !node.input[2].is_empty() {
                    Some(get(&node.input[2])?)
                } else {
                    None
                };

                let sizes = if node.input.len() > 3 && !node.input[3].is_empty() {
                    Some(get(&node.input[3])?)
                } else {
                    None
                };

                let output_dims = match (scales, sizes) {
                    (Some(_), Some(_)) => {
                        bail!("Scales and sizes cannot both be set for Resize operation")
                    }
                    (Some(scales_tensor), None) => {
                        let scale_values = scales_tensor.to_dtype(DType::F32)?.to_vec1::<f32>()?;
                        input
                            .dims()
                            .iter()
                            .enumerate()
                            .map(|(i, &d)| ((d as f32) * scale_values[i]).floor() as usize)
                            .collect::<Vec<_>>()
                    }
                    (None, Some(sizes_tensor)) => read_i64_vec(sizes_tensor)?
                        .into_iter()
                        .map(|d| d as usize)
                        .collect::<Vec<_>>(),
                    (None, None) => bail!("Either scales or sizes should be present"),
                };

                let coordinate_transformation_mode =
                    get_attr_opt::<str>(node, "coordinate_transformation_mode")?
                        .unwrap_or("half_pixel");
                let mode = get_attr_opt::<str>(node, "mode")?.unwrap_or("nearest");
                let nearest_mode =
                    get_attr_opt::<str>(node, "nearest_mode")?.unwrap_or("round_prefer_floor");

                if mode != "nearest" {
                    bail!("Unsupported resize mode: {}", mode);
                }

                let output = if input.rank() == 4
                    && nearest_mode == "floor"
                    && coordinate_transformation_mode == "asymmetric"
                {
                    input.upsample_nearest2d(output_dims[2], output_dims[3])?
                } else {
                    let mut out = input.clone();
                    for (ax, (&in_sz, &out_sz)) in
                        input.dims().iter().zip(output_dims.iter()).enumerate()
                    {
                        if in_sz == out_sz {
                            continue;
                        }
                        let scale = (out_sz as f64) / (in_sz.max(1) as f64);
                        let mut idxs = Vec::with_capacity(out_sz);
                        for o in 0..out_sz {
                            let x_orig = match coordinate_transformation_mode {
                                "asymmetric" => (o as f64) / scale,
                                "pytorch_half_pixel" => {
                                    if out_sz > 1 {
                                        (o as f64 + 0.5) / scale - 0.5
                                    } else {
                                        0.0
                                    }
                                }
                                "align_corners" => {
                                    if out_sz > 1 {
                                        (o as f64) * ((in_sz - 1) as f64) / ((out_sz - 1) as f64)
                                    } else {
                                        0.0
                                    }
                                }
                                _ => (o as f64 + 0.5) / scale - 0.5, // half_pixel
                            };
                            let nearest = match nearest_mode {
                                "floor" => x_orig.floor(),
                                "ceil" => x_orig.ceil(),
                                "round_prefer_ceil" => (x_orig + 0.5).floor(),
                                _ => {
                                    // round_prefer_floor
                                    let f = x_orig.floor();
                                    if (x_orig - f) == 0.5 {
                                        f
                                    } else {
                                        x_orig.round()
                                    }
                                }
                            };
                            let clamped = (nearest as i64).clamp(0, in_sz.saturating_sub(1) as i64);
                            idxs.push(clamped);
                        }
                        let idx_t = Tensor::from_vec(idxs, (out_sz,), out.device())?;
                        out = out.index_select(&idx_t, ax)?;
                    }
                    out
                };

                values.insert(node.output[0].clone(), output);
            }
            "Trilu" => {
                let input = get(&node.input[0])?;

                // Get the diagonal offset 'k' from the second input if provided
                let k = if node.input.len() > 1 && !node.input[1].is_empty() {
                    to_vec0_flexible::<i64>(get(&node.input[1])?)?
                } else {
                    0
                };

                // Get the 'upper' attribute
                let upper = get_attr_opt::<i64>(node, "upper")?.copied().unwrap_or(1);

                // For batched inputs, we need to handle each matrix separately
                let dims = input.dims();
                if dims.len() < 2 {
                    bail!("Trilu expects input with at least 2 dimensions: {:?}", dims);
                }

                // Get the last two dimensions which represent the matrix
                let n = dims[dims.len() - 2];
                let m = dims[dims.len() - 1];
                let max_dim = std::cmp::max(n, m);

                // Handle the diagonal offset k
                let mask = if k != 0 {
                    let mut data = vec![0u32; n * m];
                    for i in 0..n {
                        for j in 0..m {
                            if (upper != 0 && (j as i64) >= (i as i64) + k)
                                || (upper == 0 && (j as i64) <= (i as i64) + k)
                            {
                                data[i * m + j] = 1u32;
                            }
                        }
                    }
                    Tensor::from_vec(data, (n, m), input.device())?.to_dtype(input.dtype())?
                } else if upper == 0 {
                    Tensor::tril2(max_dim, input.dtype(), input.device())?
                } else {
                    Tensor::triu2(max_dim, input.dtype(), input.device())?
                };

                let final_mask = if n != m {
                    mask.narrow(0, 0, n)?.narrow(1, 0, m)?
                } else {
                    mask
                };

                let output = (input * &final_mask)?;

                values.insert(node.output[0].clone(), output);
            }
            "ScatterND" => {
                let data = get(&node.input[0])?;

                let indices = get(&node.input[1])?;
                let indices = indices.to_dtype(DType::I64)?;

                let updates = get(&node.input[2])?;

                let reduction = get_attr_opt::<str>(node, "reduction")?.unwrap_or("none");

                let indices_shape = indices.dims();
                let data_shape = data.dims();
                let _updates_shape = updates.dims();

                // Last dimension of indices represents the depth of indexing
                let k = *indices_shape.last().unwrap();

                if k > data.rank() {
                    bail!("ScatterND expects k (indices.shape[-1]) to be at most the rank of data");
                }

                let num_updates = indices_shape[..indices_shape.len() - 1]
                    .iter()
                    .product::<usize>();

                let flat_indices = if indices.rank() == 1 && k == 1 {
                    indices.unsqueeze(0)?
                } else {
                    indices.reshape((num_updates, k))?
                };

                // Calculate the shape of each update element
                let update_element_shape = if k < data_shape.len() {
                    data_shape[k..].to_vec()
                } else {
                    vec![]
                };

                // Expected shape for updates based on indices and target tensor
                let expected_updates_shape = {
                    let mut shape = indices_shape[..indices_shape.len() - 1].to_vec();
                    shape.extend(&update_element_shape);
                    shape
                };

                // Validate or reshape updates to expected shape
                let updates = if updates.dims() != expected_updates_shape {
                    if updates.rank() == 0 {
                        // Handle scalar updates
                        let mut target_shape = vec![num_updates];
                        target_shape.extend(&update_element_shape);
                        updates.broadcast_as(target_shape)?
                    } else {
                        // Try to broadcast or reshape updates to expected shape
                        let flat_shape =
                            vec![num_updates, update_element_shape.iter().product::<usize>()];
                        let flattened = updates.reshape(flat_shape)?;
                        flattened.reshape(expected_updates_shape)?
                    }
                } else {
                    updates.clone()
                };

                let mut output = data.clone();

                // convert indices to flat indices
                let mut flat_output = output.flatten_all()?;
                let flat_updates = if update_element_shape.is_empty() {
                    updates.reshape(num_updates)?
                } else {
                    let product = update_element_shape.iter().product::<usize>();
                    updates.reshape((num_updates, product))?
                };

                // Calculate strides for the output tensor
                let mut strides: Vec<usize> = vec![1];
                for i in (0..data_shape.len() - 1).rev() {
                    strides.push(strides.last().unwrap() * data_shape[i + 1]);
                }
                strides.reverse();

                // Process each update
                for i in 0..num_updates {
                    let index_slice = flat_indices.narrow(0, i, 1)?;
                    let indices_vec = index_slice.squeeze(0)?.to_vec1::<i64>()?;

                    // Convert multi-dimensional indices to flat index
                    let mut flat_idx: usize = 0;
                    for (dim, &idx) in indices_vec.iter().enumerate() {
                        let dim_size = data_shape[dim] as i64;
                        let norm_idx = if idx < 0 { dim_size + idx } else { idx };

                        if norm_idx < 0 || norm_idx >= dim_size {
                            bail!(
                                "Index {} out of bounds for dimension {} with size {}",
                                idx,
                                dim,
                                dim_size
                            );
                        }

                        flat_idx += (norm_idx as usize) * strides[dim];
                    }

                    // Extract current update
                    let update_slice = if update_element_shape.is_empty() {
                        flat_updates.narrow(0, i, 1)?.squeeze(0)?
                    } else {
                        flat_updates.narrow(0, i, 1)?
                    };

                    match reduction {
                        "add" => {
                            if update_element_shape.is_empty() {
                                let existing = flat_output.narrow(0, flat_idx, 1)?;
                                let new_value = existing.add(&update_slice.unsqueeze(0)?)?;
                                flat_output = flat_output.slice_scatter(&new_value, 0, flat_idx)?;
                            } else {
                                let slice_size = update_element_shape.iter().product::<usize>();
                                let existing = flat_output.narrow(0, flat_idx, slice_size)?;
                                let new_value = existing.add(&update_slice)?;
                                flat_output = flat_output.slice_scatter(&new_value, 0, flat_idx)?;
                            }
                        }
                        "none" => {
                            if update_element_shape.is_empty() {
                                flat_output = flat_output.slice_scatter(
                                    &update_slice.unsqueeze(0)?,
                                    0,
                                    flat_idx,
                                )?;
                            } else {
                                flat_output =
                                    flat_output.slice_scatter(&update_slice, 0, flat_idx)?;
                            }
                        }
                        // The spec's other reductions are mul, min and max. `"none" | _`
                        // routed them here, so a graph asking for one got the `none`
                        // answer — an overwrite where a reduction was requested, with no
                        // error. Refusing is the only honest answer until they exist.
                        reduction => {
                            bail!("ScatterND reduction {reduction} is not supported")
                        }
                    }
                }

                // Reshape flat output back to original shape
                output = flat_output.reshape(data_shape.to_vec())?;

                values.insert(node.output[0].clone(), output);
            }
            "DequantizeLinear" => {
                let output =
                    crate::quantized::eval_dequantize_linear(node, &values.0, &quant_tensors)?;
                values.insert(node.output[0].clone(), output);
            }
            // Named WITH its domain: `ai.onnx` and `ai.onnx.ml` both define a `Cast`,
            // so an operator name alone does not say which operator is missing.
            op_type => bail!("unsupported ai.onnx op_type {op_type} for op {node:?}"),
        }
    }
    graph
        .output
        .iter()
        .map(|output| match values.remove(&output.name) {
            None => bail!("cannot find output {}", output.name),
            Some(value) => Ok((output.name.clone(), value)),
        })
        .collect()
}

/// Check a bound value's shape against the one a graph input declares.
///
/// Shared by the two kinds of value a declared tensor input can carry, so a
/// `tensor(string)` input is checked exactly as strictly as a numeric one.
fn check_dims(name: &str, declared: &Option<onnx::TensorShapeProto>, dims: &[usize]) -> Result<()> {
    let Some(shape) = declared else {
        return Ok(());
    };
    if shape.dim.len() != dims.len() {
        bail!(
            "unexpected rank for {name}, got {:?}, expected {dims:?}",
            shape.dim
        )
    }
    for (idx, (d, &dim)) in shape.dim.iter().zip(dims.iter()).enumerate() {
        match &d.value {
            Some(onnx::tensor_shape_proto::dimension::Value::DimValue(v)) => {
                if *v as usize != dim {
                    bail!(
                        "unexpected dim {idx} for {name}, got {:?}, expected {dims:?}",
                        shape.dim
                    )
                }
            }
            // A symbolic dimension names a batch size rather than fixing one.
            Some(onnx::tensor_shape_proto::dimension::Value::DimParam(_)) | None => (),
        }
    }
    Ok(())
}

fn broadcast_shape(shape_a: &[usize], shape_b: &[usize]) -> Result<Vec<usize>> {
    let (longest, shortest) = if shape_a.len() > shape_b.len() {
        (shape_a, shape_b)
    } else {
        (shape_b, shape_a)
    };
    let diff = longest.len() - shortest.len();
    let mut target_shape = longest[0..diff].to_vec();
    for (dim1, dim2) in longest[diff..].iter().zip(shortest.iter()) {
        if *dim1 == *dim2 || *dim2 == 1 || *dim1 == 1 {
            target_shape.push(usize::max(*dim1, *dim2));
        } else {
            bail!(
                "Expand: incompatible shapes for broadcast, {:?} and {:?}",
                shape_a,
                shape_b
            );
        }
    }
    Ok(target_shape)
}

fn broadcast_shape_from_many(shapes: &[&[usize]]) -> Result<Vec<usize>> {
    if shapes.is_empty() {
        return Ok(Vec::new());
    }
    let mut shape_out = shapes[0].to_vec();
    for shape in shapes[1..].iter() {
        shape_out = broadcast_shape(&shape_out, shape)?;
    }
    Ok(shape_out)
}

/// Extract scalar from tensors that may be wrapped in extra dimensions.
/// Some ONNX exports use shape [1] or [1,1] where scalars are expected.
/// Only accepts single-element tensors; multi-element tensors still fail.
fn to_scalar_flexible<T: hanzo_ml::WithDType>(t: &Tensor) -> Result<T> {
    if t.rank() > 0 && t.elem_count() == 1 {
        t.flatten_all()?.i(0)?.to_scalar::<T>()
    } else {
        t.to_scalar::<T>()
    }
}

/// Same as to_scalar_flexible but returns via to_vec0 for types that need it.
fn to_vec0_flexible<T: hanzo_ml::WithDType>(t: &Tensor) -> Result<T> {
    if t.rank() > 0 && t.elem_count() == 1 {
        t.flatten_all()?.i(0)?.to_vec0::<T>()
    } else {
        t.to_vec0::<T>()
    }
}

pub(crate) fn read_i64_scalar(t: &Tensor) -> Result<i64> {
    match t.dtype() {
        DType::I64 => to_vec0_flexible::<i64>(t),
        DType::I32 | DType::I16 | DType::U32 | DType::U8 => {
            to_vec0_flexible::<i64>(&t.to_dtype(DType::I64)?)
        }
        other => bail!("expected integer scalar tensor, got {other:?}"),
    }
}

pub(crate) fn read_i64_vec(t: &Tensor) -> Result<Vec<i64>> {
    match t.dtype() {
        DType::I64 => t.to_vec1::<i64>(),
        DType::I32 | DType::I16 | DType::U32 | DType::U8 => {
            t.to_dtype(DType::I64)?.to_vec1::<i64>()
        }
        other => bail!("expected integer 1D tensor, got {other:?}"),
    }
}

pub(crate) fn normalize_axes(axes: &[i64], rank: usize) -> Result<Vec<usize>> {
    let mut out = Vec::with_capacity(axes.len());
    for &a in axes {
        let norm = if a < 0 { rank as i64 + a } else { a };
        if norm < 0 || norm >= rank as i64 {
            bail!("axis {a} out of bounds for rank {rank}");
        }
        let u = norm as usize;
        if !out.contains(&u) {
            out.push(u);
        }
    }
    Ok(out)
}

fn resolve_reduce_axes(
    node: &onnx::NodeProto,
    axes_t: Option<Result<&Tensor>>,
    rank: usize,
    noop_with_empty_axes: i64,
) -> Result<Vec<usize>> {
    let has_axes_input = matches!(axes_t, Some(Ok(_)));
    let raw_axes = match axes_t {
        Some(Ok(axes)) => Some(read_i64_vec(axes)?),
        Some(Err(_)) | None => get_attr_opt::<[i64]>(node, "axes")?.map(|axes| axes.to_vec()),
    };
    match raw_axes {
        Some(axes) if axes.is_empty() => {
            if noop_with_empty_axes == 1 {
                Ok(vec![])
            } else {
                Ok((0..rank).collect())
            }
        }
        Some(axes) => normalize_axes(&axes, rank),
        None => {
            if noop_with_empty_axes == 1 && has_axes_input {
                Ok(vec![])
            } else {
                Ok((0..rank).collect())
            }
        }
    }
}
