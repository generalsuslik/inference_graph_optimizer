//! Static activation memory for a sequential node order, without aliasing or in-place writes.

mod planner;
pub use planner::{Allocation, Plan, Strategy, plan};

use std::collections::{HashMap, HashSet};

use anyhow::{Context, Result};
use onnx_ir::{Graph, NodeId, ValueId};

#[derive(Clone, Debug)]
pub struct Lifetime {
    pub value: ValueId,
    pub size_bytes: usize,
    /// Inclusive positions in `MemoryReport::order`.
    pub first: usize,
    /// `order.len()` means this value is retained as a graph output.
    pub last: usize,
}

#[derive(Debug)]
pub struct MemoryReport {
    pub order: Vec<NodeId>,
    pub lifetimes: Vec<Lifetime>,
    /// Live activation bytes at each node, then at the end of execution.
    pub live_bytes: Vec<usize>,
    pub no_reuse_bytes: usize,
    /// Lower bound on an arena under these lifetimes, before alignment and fragmentation.
    pub peak_live_bytes: usize,
}

/// Inputs and initializers are excluded. Every named node output gets its own allocation,
/// including unused outputs. An empty name denotes an omitted optional output.
pub fn analyze(graph: &Graph) -> Result<MemoryReport> {
    let order = graph.topo_order().context("memory analysis: graph has a cycle")?;
    let outputs: HashSet<_> = graph.outputs.iter().copied().collect();
    let mut lifetimes = Vec::new();
    let mut by_value = HashMap::new();
    let mut no_reuse_bytes = 0usize;

    for (step, &id) in order.iter().enumerate() {
        let node = graph.node(id).expect("topo_order yields live nodes");
        for &id in &node.outputs {
            let value = graph.value(id).context("memory analysis: invalid output ValueId")?;
            if value.name.is_empty() {
                continue;
            }
            let ty = value.ty.as_ref().with_context(|| {
                format!(
                    "memory analysis: value `{}` has no static tensor type; run shape inference first",
                    value.name
                )
            })?;
            let size_bytes = if ty.dims.contains(&0) {
                0
            } else {
                ty.dims
                    .iter()
                    .try_fold(ty.elem.size(), |bytes, &dim| bytes.checked_mul(dim))
                    .with_context(|| format!("memory analysis: byte size overflows for `{}`", value.name))?
            };
            no_reuse_bytes = no_reuse_bytes
                .checked_add(size_bytes)
                .context("memory analysis: total activation bytes overflow")?;
            by_value.insert(id, lifetimes.len());
            lifetimes.push(Lifetime {
                value: id,
                size_bytes,
                first: step,
                last: if outputs.contains(&id) { order.len() } else { step },
            });
        }
    }

    // Read input slots directly: duplicate reads only extend a lifetime, never its size.
    for (step, &id) in order.iter().enumerate() {
        for input in &graph.node(id).expect("topo_order yields live nodes").inputs {
            if let Some(&index) = by_value.get(input) {
                lifetimes[index].last = lifetimes[index].last.max(step);
            }
        }
    }

    let mut born = vec![0usize; order.len() + 1];
    let mut died = vec![0usize; order.len() + 1];
    for tensor in &lifetimes {
        // Each bucket is at most no_reuse_bytes, whose sum was checked above.
        born[tensor.first] += tensor.size_bytes;
        died[tensor.last] += tensor.size_bytes;
    }
    let mut live = 0;
    let mut live_bytes = Vec::with_capacity(born.len());
    for (born, died) in born.into_iter().zip(died) {
        live += born;
        live_bytes.push(live);
        live -= died; // Free after measuring: inputs and outputs coexist at this step.
    }
    let peak_live_bytes = live_bytes.iter().copied().max().unwrap_or(0);
    Ok(MemoryReport {
        order,
        lifetimes,
        live_bytes,
        no_reuse_bytes,
        peak_live_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_ir::{Attrs, ElemType, OpType, Tensor, TensorType};

    fn value(graph: &mut Graph, name: &str, dims: Vec<usize>) -> ValueId {
        let id = graph.add_value(name);
        graph.set_type(id, TensorType::new(ElemType::Float, dims));
        id
    }

    fn node(graph: &mut Graph, inputs: &[ValueId], outputs: &[ValueId]) -> NodeId {
        graph.add_node(
            OpType::Other("Test".into()),
            "test",
            inputs.to_vec(),
            outputs.to_vec(),
            Attrs::default(),
        )
    }

    #[test]
    fn inputs_and_outputs_coexist_at_the_same_node() {
        let mut graph = Graph::new();
        let x = graph.add_value("x"); // Caller-owned input needs no declared size.
        graph.inputs.push(x);
        let [a, b, c] = ["a", "b", "c"].map(|name| value(&mut graph, name, vec![1]));
        node(&mut graph, &[x], &[a]);
        node(&mut graph, &[a], &[b]);
        node(&mut graph, &[b], &[c]);
        graph.outputs.push(c);
        let report = analyze(&graph).unwrap();
        assert_eq!(report.no_reuse_bytes, 12);
        assert_eq!(report.peak_live_bytes, 8);
        assert_eq!(report.live_bytes, [4, 8, 8, 4]);
    }

    #[test]
    fn graph_outputs_stay_live_until_the_end() {
        let mut graph = Graph::new();
        let [a, b, c] = ["a", "b", "c"].map(|name| value(&mut graph, name, vec![1]));
        node(&mut graph, &[], &[a]);
        node(&mut graph, &[a], &[b]);
        node(&mut graph, &[b], &[c]);
        graph.outputs = vec![a, c];
        let report = analyze(&graph).unwrap();
        assert_eq!(report.live_bytes, [4, 8, 12, 8]);
        assert_eq!(report.lifetimes[0].last, report.order.len());
    }

    #[test]
    fn repeated_input_slots_are_counted_once() {
        let mut graph = Graph::new();
        let a = value(&mut graph, "a", vec![2]);
        let b = value(&mut graph, "b", vec![2]);
        node(&mut graph, &[], &[a]);
        node(&mut graph, &[a, a], &[b]);
        assert_eq!(analyze(&graph).unwrap().live_bytes, [8, 16, 0]);
    }

    #[test]
    fn fanout_uses_the_last_consumer() {
        let mut graph = Graph::new();
        let [a, b, c, d] = ["a", "b", "c", "d"].map(|name| value(&mut graph, name, vec![1]));
        node(&mut graph, &[], &[a]);
        node(&mut graph, &[a], &[b]);
        node(&mut graph, &[a], &[c]);
        node(&mut graph, &[b, c], &[d]);
        assert_eq!(analyze(&graph).unwrap().live_bytes, [4, 8, 12, 12, 0]);
    }

    #[test]
    fn named_unused_outputs_need_memory_but_omitted_outputs_do_not() {
        let mut graph = Graph::new();
        let a = value(&mut graph, "a", vec![1]);
        let unused = value(&mut graph, "unused", vec![2]);
        let omitted = graph.add_value("");
        node(&mut graph, &[], &[a, unused, omitted]);
        graph.outputs.push(a);
        let report = analyze(&graph).unwrap();
        assert_eq!(report.live_bytes, [12, 4]);
        assert_eq!(report.lifetimes.len(), 2);
    }

    #[test]
    fn excludes_initializers_and_removed_values() {
        let mut graph = Graph::new();
        let w = graph.add_initializer("w", Tensor::filled(vec![100], 1.0));
        let dead = graph.add_value("dead"); // No type, but its node has been removed.
        let id = node(&mut graph, &[], &[dead]);
        graph.remove_node(id);
        let a = value(&mut graph, "a", vec![2]);
        node(&mut graph, &[w], &[a]);
        assert_eq!(analyze(&graph).unwrap().no_reuse_bytes, 8);
    }

    #[test]
    fn uses_topological_order_instead_of_creation_order() {
        let mut graph = Graph::new();
        let a = value(&mut graph, "a", vec![1]);
        let b = value(&mut graph, "b", vec![1]);
        let second = node(&mut graph, &[a], &[b]);
        let first = node(&mut graph, &[], &[a]);
        let report = analyze(&graph).unwrap();
        assert_eq!(report.order, [first, second]);
        assert_eq!((report.lifetimes[0].first, report.lifetimes[0].last), (0, 1));
    }

    #[test]
    fn missing_shape_names_the_value() {
        let mut graph = Graph::new();
        let a = graph.add_value("unknown_shape");
        node(&mut graph, &[], &[a]);
        assert!(analyze(&graph).unwrap_err().to_string().contains("unknown_shape"));
    }

    #[test]
    fn scalars_empty_tensors_and_non_float_outputs() {
        let mut graph = Graph::new();
        let scalar = value(&mut graph, "scalar", vec![]);
        let empty = value(&mut graph, "empty", vec![usize::MAX, 2, 0]);
        let ids = graph.add_value("ids");
        graph.set_type(ids, TensorType::new(ElemType::Int64, vec![3]));
        node(&mut graph, &[], &[scalar, empty, ids]);
        assert_eq!(analyze(&graph).unwrap().no_reuse_bytes, 28);
    }

    #[test]
    fn rejects_tensor_size_and_total_size_overflow() {
        let mut graph = Graph::new();
        let a = value(&mut graph, "huge", vec![usize::MAX]);
        node(&mut graph, &[], &[a]);
        assert!(analyze(&graph).unwrap_err().to_string().contains("overflows"));
        graph.set_type(a, TensorType::new(ElemType::UInt8, vec![usize::MAX]));
        let b = value(&mut graph, "extra", vec![1]);
        node(&mut graph, &[], &[b]);
        assert!(analyze(&graph).unwrap_err().to_string().contains("total activation"));
    }

    #[test]
    fn empty_graph_and_cycle() {
        let mut graph = Graph::new();
        let report = analyze(&graph).unwrap();
        assert_eq!(report.live_bytes, [0]);
        assert_eq!(report.peak_live_bytes, 0);
        let a = value(&mut graph, "a", vec![1]);
        let b = value(&mut graph, "b", vec![1]);
        node(&mut graph, &[a], &[b]);
        node(&mut graph, &[b], &[a]);
        assert!(analyze(&graph).unwrap_err().to_string().contains("cycle"));
    }
}
