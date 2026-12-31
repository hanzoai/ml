use hanzo_ml::{bail, Result};
use prost::Message;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};

pub mod onnx {
    // prost-build writes this module from onnx.proto3; the doc comments are the
    // upstream proto's, reflowed by the generator. The lint is about source we do
    // not author and cannot edit, so it is allowed here and nowhere wider.
    #![allow(clippy::doc_overindented_list_items)]
    include!(concat!(env!("OUT_DIR"), "/onnx.rs"));
}

pub mod eval;
mod ml;
pub mod quantized;
pub mod value;
pub use eval::{dtype, simple_eval, Domain};
pub use value::{Key, Labels, Table, Text, Value};

pub fn read_file<P: AsRef<std::path::Path>>(p: P) -> Result<onnx::ModelProto> {
    let path = p.as_ref();
    let buf = std::fs::read(path)?;
    let mut model = onnx::ModelProto::decode(buf.as_slice()).map_err(hanzo_ml::Error::wrap)?;
    if let Some(graph) = model.graph.as_mut() {
        let base_dir = path.parent().unwrap_or_else(|| Path::new("."));
        let mut files = HashMap::new();
        load_external_graph(graph, base_dir, &mut files)?;
    }
    Ok(model)
}

fn resolve_external_tensor(
    t: &mut onnx::TensorProto,
    base_dir: &Path,
    files: &mut HashMap<PathBuf, File>,
) -> Result<()> {
    if t.data_location != onnx::tensor_proto::DataLocation::External as i32 {
        return Ok(());
    }
    let mut location: Option<&str> = None;
    let mut offset: u64 = 0;
    let mut length: Option<usize> = None;
    for entry in &t.external_data {
        match entry.key.as_str() {
            "location" => location = Some(entry.value.as_str()),
            "offset" => {
                offset = entry.value.parse::<u64>().map_err(|e| {
                    hanzo_ml::Error::Msg(format!(
                        "invalid external_data offset {:?} for {}: {e}",
                        entry.value, t.name
                    ))
                })?;
            }
            "length" => {
                length = Some(entry.value.parse::<usize>().map_err(|e| {
                    hanzo_ml::Error::Msg(format!(
                        "invalid external_data length {:?} for {}: {e}",
                        entry.value, t.name
                    ))
                })?);
            }
            _ => {}
        }
    }
    let rel = location.ok_or_else(|| {
        hanzo_ml::Error::Msg(format!(
            "external TensorProto {} missing 'location' entry",
            t.name
        ))
    })?;
    let rel_path = Path::new(rel);
    if rel_path.is_absolute()
        || rel_path.components().any(|c| {
            matches!(
                c,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        })
    {
        bail!(
            "external_data location {rel:?} for {} must stay within model directory",
            t.name
        );
    }
    let full_path = base_dir.join(rel_path);
    let file = match files.entry(full_path.clone()) {
        std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
        std::collections::hash_map::Entry::Vacant(e) => e.insert(File::open(&full_path)?),
    };
    let file_len = file.metadata()?.len();
    if offset > file_len {
        bail!(
            "external_data offset {offset} past EOF ({file_len}) in {}",
            full_path.display()
        );
    }
    let read_len = match length {
        Some(len) => len,
        None => usize::try_from(file_len - offset).map_err(|_| {
            hanzo_ml::Error::Msg(format!("external_data length overflow for {}", t.name))
        })?,
    };
    file.seek(SeekFrom::Start(offset))?;
    let mut raw = vec![0u8; read_len];
    file.read_exact(&mut raw)?;
    t.raw_data = raw;
    t.data_location = onnx::tensor_proto::DataLocation::Default as i32;
    t.external_data.clear();
    Ok(())
}

fn load_external_graph(
    graph: &mut onnx::GraphProto,
    base_dir: &Path,
    files: &mut HashMap<PathBuf, File>,
) -> Result<()> {
    for t in &mut graph.initializer {
        resolve_external_tensor(t, base_dir, files)?;
    }
    for node in &mut graph.node {
        for attr in &mut node.attribute {
            if let Some(t) = attr.t.as_mut() {
                resolve_external_tensor(t, base_dir, files)?;
            }
            for t in &mut attr.tensors {
                resolve_external_tensor(t, base_dir, files)?;
            }
            if let Some(g) = attr.g.as_mut() {
                load_external_graph(g, base_dir, files)?;
            }
            for g in &mut attr.graphs {
                load_external_graph(g, base_dir, files)?;
            }
        }
    }
    Ok(())
}
