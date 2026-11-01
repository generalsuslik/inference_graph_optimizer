//! Conversion between ONNX protobuf models and the [`onnx_ir`] graph.

mod export;
mod import;

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};
use onnx_ir::{Graph, NodeId, ValueId};
use onnx_proto::{AttributeProto, ModelProto, TensorProto};

/// Domain of the onnxruntime contrib ops, `FusedConv` among them.
pub const MS_DOMAIN: &str = "com.microsoft";

/// An ONNX model opened for optimization.
///
/// [`Model::graph`] is what passes see and rewrite. Whatever the IR has no room for is kept
/// alongside it and goes back into the model on export.
pub struct Model {
    pub graph: Graph,
    /// The loaded model minus its nodes and initializers, which live in `graph` instead.
    proto: ModelProto,
    /// Initializers that are not plain f32 tensors, so the IR does not model them.
    opaque_initializers: HashMap<ValueId, TensorProto>,
    /// Node attributes of a kind `Attr` has no variant for.
    opaque_attrs: HashMap<NodeId, Vec<AttributeProto>>,
    /// Domains of imported nodes outside the default ONNX domain.
    domains: HashMap<NodeId, String>,
}

impl Model {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        Self::from_proto(onnx_proto::load_model(path)?)
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        onnx_proto::save_model(path, &self.to_proto()?)
    }

    /// Logical dense bytes of retained initializers, including non-f32 constants. This excludes
    /// protobuf overhead and runtime weight packing, and does not load external tensor data.
    pub fn initializer_bytes(&self) -> Result<usize> {
        let needed = |id| self.graph.value(id).is_some_and(|v| !v.consumers.is_empty()) || self.graph.is_output(id);
        let mut total = 0usize;
        for (id, tensor) in self.graph.initializers().filter(|&(id, _)| needed(id)) {
            let size = tensor.data.len().checked_mul(4)
                .with_context(|| format!("initializer {:?}: byte size overflows", id))?;
            total = total.checked_add(size).context("total initializer bytes overflow")?;
        }
        for (&id, tensor) in self.opaque_initializers.iter().filter(|&(&id, _)| needed(id)) {
            let name = self.graph.value(id).expect("initializer has a value").name.as_str();
            let elem = tensor.data_type
                .and_then(|kind| onnx_proto::tensor_proto::DataType::try_from(kind).ok())
                .and_then(import::elem_type)
                .with_context(|| format!("initializer `{name}` has no supported fixed-width element type"))?;
            let dims = tensor.dims.iter().map(|&dim| usize::try_from(dim))
                .collect::<std::result::Result<Vec<_>, _>>()
                .with_context(|| format!("initializer `{name}` has invalid dimensions"))?;
            let size = if dims.contains(&0) {
                0
            } else {
                dims.iter().try_fold(elem.size(), |bytes, &dim| bytes.checked_mul(dim))
                    .with_context(|| format!("initializer `{name}`: byte size overflows"))?
            };
            total = total.checked_add(size).context("total initializer bytes overflow")?;
        }
        Ok(total)
    }
}

fn is_default_domain(domain: &str) -> bool {
    domain.is_empty() || domain == "ai.onnx"
}

#[cfg(test)]
mod memory_tests {
    use super::*;
    use onnx_ir::{Attrs, OpType, Tensor};
    use onnx_proto::{GraphProto, NodeProto, ValueInfoProto};
    use onnx_proto::tensor_proto::{DataLocation, DataType};

    fn opaque(dims: Vec<i64>, kind: DataType) -> Model {
        Model::from_proto(ModelProto {
            graph: Some(GraphProto {
                initializer: vec![TensorProto {
                    name: Some("constant".into()),
                    dims,
                    data_type: Some(kind as i32),
                    data_location: Some(DataLocation::External as i32),
                    ..Default::default()
                }],
                // Retain the initializer even though no node reads it.
                output: vec![ValueInfoProto { name: Some("constant".into()), ..Default::default() }],
                ..Default::default()
            }),
            ..Default::default()
        }).unwrap()
    }

    #[test]
    fn counts_non_float_initializers_without_reading_external_data() {
        let mut model = opaque(vec![3], DataType::Int64);
        let w = model.graph.add_initializer("w", Tensor::filled(vec![2], 1.0));
        let y = model.graph.add_value("y");
        model.graph.add_node(OpType::Identity, "identity", vec![w, w], vec![y], Attrs::default());
        assert_eq!(model.initializer_bytes().unwrap(), 24 + 8);
    }

    #[test]
    fn matches_exporter_retention_instead_of_counting_dead_initializers() {
        let mut model = opaque(vec![3], DataType::Int64);
        model.graph.outputs.clear();
        model.graph.add_initializer("unused", Tensor::filled(vec![100], 0.0));
        assert_eq!(model.initializer_bytes().unwrap(), 0);
        assert!(model.to_proto().unwrap().graph.unwrap().initializer.is_empty());
    }

    #[test]
    fn newly_folded_weights_need_no_value_info() {
        let mut model = opaque(vec![3], DataType::Int64);
        model.graph.outputs.clear();
        let folded = model.graph.add_initializer("folded", Tensor::filled(vec![5], 1.0));
        model.graph.outputs.push(folded);
        assert_eq!(model.initializer_bytes().unwrap(), 20);
    }

    #[test]
    fn checks_opaque_sizes_and_rejects_unknown_widths() {
        assert_eq!(opaque(vec![], DataType::Int64).initializer_bytes().unwrap(), 8);
        assert_eq!(opaque(vec![i64::MAX, 3, 0], DataType::Int64).initializer_bytes().unwrap(), 0);
        assert!(opaque(vec![-1], DataType::Int64).initializer_bytes().is_err());
        assert!(opaque(vec![i64::MAX, 3], DataType::Int64).initializer_bytes().is_err());
        assert!(opaque(vec![1], DataType::String).initializer_bytes().is_err());
    }

    #[test]
    fn imported_constant_nodes_are_counted_as_initializers() {
        let model = Model::from_proto(ModelProto {
            graph: Some(GraphProto {
                node: vec![NodeProto {
                    op_type: Some("Constant".into()),
                    output: vec!["shape".into()],
                    attribute: vec![AttributeProto {
                        name: Some("value_ints".into()),
                        ints: vec![1, 2],
                        ..Default::default()
                    }],
                    ..Default::default()
                }],
                output: vec![ValueInfoProto { name: Some("shape".into()), ..Default::default() }],
                ..Default::default()
            }),
            ..Default::default()
        }).unwrap();
        assert_eq!(model.graph.node_count(), 0);
        assert_eq!(model.initializer_bytes().unwrap(), 16);
    }
}
