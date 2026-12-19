//! Offline Vulkan compilation for a fixed, untyped compute pipeline ABI.
use cubecl::Compiler;
use cubecl_spirv::{GLCompute, SpirvCompiler};
use hanzo_kernel::prelude::*;

use rspirv::{
    binary::Assemble,
    dr::{Instruction, Module, Operand as O},
    spirv::{Capability, Decoration as D, MemoryModel, Op, StorageClass as SC},
};
use std::path::Path;

// A separate, deliberately narrow ABI pass for the Vulkan launcher. CubeCL
// normally supplies array sizes in a tail SSBO. This unchecked kernel never
// reads them. It takes a fixed array of launcher metadata instead. A change
// to that ABI is a build error, never a runtime guess about binding order.
fn binding(m: &Module, slot: u32) -> u32 {
    let ids: Vec<_> = m
        .annotations
        .iter()
        .filter_map(|a| match &a.operands[..] {
            [O::IdRef(v), O::Decoration(D::Binding), O::LiteralBit32(b)] if *b == slot => Some(*v),
            _ => None,
        })
        .collect();
    assert_eq!(ids.len(), 1, "missing or duplicate binding {slot}");
    ids[0]
}
fn ty(m: &Module, id: u32) -> &Instruction {
    m.types_global_values
        .iter()
        .find(|i| i.result_id == Some(id))
        .expect("type")
}

fn fixed_params(mut m: Module) -> Module {
    let interfaces: Vec<_> = (0..6).map(|b| binding(&m, b)).collect();
    let (pc, extra) = (interfaces[4], interfaces[5]);
    let pc_pointer = ty(&m, pc).result_type.unwrap();
    let block = ty(&m, pc_pointer).operands[1].unwrap_id_ref();
    let array = ty(&m, block).operands[0].unwrap_id_ref();
    assert_eq!(ty(&m, array).class.opcode, Op::TypeRuntimeArray);
    let uint = ty(&m, array).operands[0].unwrap_id_ref();
    assert_eq!(
        ty(&m, uint).operands,
        [O::LiteralBit32(32), O::LiteralBit32(0)]
    );
    let mut pointers = std::collections::BTreeSet::new();
    let mut words = std::collections::BTreeSet::new();
    for op in m.functions.iter().flat_map(|f| f.all_inst_iter()) {
        assert!(
            !op.operands.contains(&O::IdRef(extra)),
            "kernel reads implicit array metadata"
        );
        if op.operands.contains(&O::IdRef(pc)) {
            assert_eq!(op.class.opcode, Op::AccessChain);
            assert_eq!(op.operands.len(), 3);
            assert_eq!(op.operands[0], O::IdRef(pc));
            let ptr = op.result_type.unwrap();
            assert_eq!(
                ty(&m, ptr).operands,
                [O::StorageClass(SC::StorageBuffer), O::IdRef(uint)]
            );
            pointers.insert(ptr);
            let index = ty(&m, op.operands[2].unwrap_id_ref());
            assert_eq!(index.class.opcode, Op::Constant);
            words.insert(index.operands[0].unwrap_literal_bit32());
        }
        // No memory barriers, atomics or subgroup intrinsics are needed by
        // scalar pointwise code. Require review before relaxing this contract.
        assert!(
            matches!(
                op.class.opcode,
                Op::Function
                    | Op::FunctionEnd
                    | Op::Label
                    | Op::Load
                    | Op::Store
                    | Op::CompositeExtract
                    | Op::AccessChain
                    | Op::IMul
                    | Op::IAdd
                    | Op::ULessThan
                    | Op::SelectionMerge
                    | Op::BranchConditional
                    | Op::Branch
                    | Op::UMod
                    | Op::UDiv
                    | Op::ShiftLeftLogical
                    | Op::FMul
                    | Op::FAdd
                    | Op::FSub
                    | Op::Return
            ),
            "review unsupported instruction {:?}",
            op.class.opcode
        );
    }
    assert_eq!(words, (0..8).collect());
    assert_eq!(pointers.len(), 1);
    let header = m.header.as_mut().unwrap();
    header.set_version(1, 3);
    let count = header.bound;
    header.bound += 1;
    let at = m
        .types_global_values
        .iter()
        .position(|i| i.result_id == Some(array))
        .unwrap();
    m.types_global_values.insert(
        at,
        Instruction::new(
            Op::Constant,
            Some(uint),
            Some(count),
            vec![O::LiteralBit32(8)],
        ),
    );
    m.types_global_values.retain(|i| i.result_id != Some(extra));
    for i in &mut m.types_global_values {
        let Some(id) = i.result_id else { continue };
        if id == array {
            *i = Instruction::new(
                Op::TypeArray,
                None,
                Some(array),
                vec![O::IdRef(uint), O::IdRef(count)],
            );
        } else if id == pc || id == pc_pointer || pointers.contains(&id) {
            assert_eq!(i.operands[0], O::StorageClass(SC::StorageBuffer));
            i.operands[0] = O::StorageClass(SC::PushConstant);
        }
    }
    m.annotations.retain(|a| {
        !matches!(a.operands.first(),Some(O::IdRef(v)) if *v==pc||*v==extra)
            && !a.operands.contains(&O::Decoration(D::Uniform))
    });
    // SPIR-V 1.3 lists only Input/Output variables on the entry point.
    for e in &mut m.entry_points {
        e.operands
            .retain(|o| !matches!(o,O::IdRef(v) if interfaces.contains(v)));
    }
    // CubeCL visits the NumWorkgroups and GlobalInvocationId builtins
    // through a hash map. Their declarations, decorations and entry-point
    // operands can come back in either order between compiler processes.
    for entry in &mut m.entry_points {
        entry.operands[3..].sort_by_key(O::unwrap_id_ref);
    }
    m.annotations.sort_by_key(|a| a.operands[0].unwrap_id_ref());
    m.types_global_values.sort_by_key(|i| {
        if i.class.opcode == Op::Variable && i.operands[0] == O::StorageClass(SC::Input) {
            i.result_id
        } else {
            None
        }
    });
    m.capabilities
        .retain(|i| i.operands == [O::Capability(Capability::Shader)]);
    m.extensions.clear();
    m.memory_model.as_mut().unwrap().operands[1] = O::MemoryModel(MemoryModel::GLSL450);
    m
}

fn compile() -> Vec<u8> {
    let mut b = KernelBuilder::default();
    let settings = KernelSettings::default()
        .cube_dim(CubeDim::new_1d(64))
        .kernel_name("main");
    settings.address_type.register(&mut b.scope);
    let f = f32::as_type(&b.scope);
    let u = u32::as_type(&b.scope);
    let x = b.input_array(f).into();
    let c = b.input_array(f).into();
    let s = b.input_array(f).into();
    let out = b.output_array(f).into();
    let cfg = b.input_array(u).into();
    hanzo_kernel::rope::rope_interleaved_strided::expand(&mut b.scope, x, c, s, out, cfg);
    let mut compiler = SpirvCompiler::<GLCompute>::default();
    let kernel = compiler
        .compile(
            b.build(settings),
            &Default::default(),
            ExecutionMode::Unchecked,
            AddressType::U32.unsigned_type(),
        )
        .unwrap();

    let module =
        fixed_params(rspirv::dr::load_words(&kernel.assembled_module).expect("CubeCL SPIR-V"));
    let bytes: Vec<u8> = module
        .assemble()
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect();
    let options = naga::front::spv::Options {
        strict_capabilities: true,
        ..Default::default()
    };
    let ir = naga::front::spv::parse_u8_slice(&bytes, &options).expect("invalid SPIR-V");
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::IMMEDIATES,
    )
    .validate(&ir)
    .expect("invalid Vulkan interface");
    assert_eq!(ir.entry_points.len(), 1);
    assert_eq!(ir.entry_points[0].workgroup_size, [64, 1, 1]);
    let mut slots = ir
        .global_variables
        .iter()
        .filter_map(|(_, v)| v.binding.as_ref().map(|b| (b.group, b.binding)))
        .collect::<Vec<_>>();
    slots.sort_unstable();
    assert_eq!(slots, [(0, 0), (0, 1), (0, 2), (0, 3)]);
    bytes
}

fn artifact() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../hanzo-ml/src/vulkan/spv/rope_i.spv")
}
fn main() {
    let path = artifact();
    let bytes = compile();
    match std::env::args().skip(1).collect::<Vec<_>>().as_slice() {
        [mode] if mode == "--write" => std::fs::write(&path, &bytes).expect("write SPIR-V"),
        [mode] if mode == "--check" => assert!(
            std::fs::read(&path).is_ok_and(|b| b == bytes),
            "stale rope_i.spv, rerun with --write"
        ),
        _ => panic!("usage: spirv-offline --check | --write"),
    };
    println!(
        "Validated interleaved RoPE, {} bytes, 4 storage buffers and 32 bytes of push constants",
        bytes.len()
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn generated_interleaved_rope_matches_vulkan_artifact() {
        let bytes = compile();
        assert_eq!(bytes, compile(), "nondeterministic kernel");
        assert!(
            std::fs::read(artifact()).is_ok_and(|b| b == bytes),
            "stale SPIR-V"
        );
    }
}
