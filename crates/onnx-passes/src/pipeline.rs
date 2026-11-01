use std::collections::BTreeMap;

use onnx_ir::Graph;

use crate::pass::{Pass};
use crate::{DCE, EliminateIdentity, FoldConstants, FoldConvBn, FuseConvRelu, FuseGelu, FuseLayerNorm};

#[derive(Debug, Default)]
pub struct Report {
    pub iterations: usize,
    pub rewrites: BTreeMap<&'static str, usize>,
    pub nodes_before: usize,
    pub nodes_after: usize,
    /// Default opset the graph declared before and after; a pass emitting a newer op raises it,
    /// which raises what the runtime has to support.
    pub opset_before: Option<i64>,
    pub opset_after: Option<i64>,
}

/// Every pass, in the order `Pipeline::standard` runs them.
fn standard_passes() -> Vec<Box<dyn Pass>> {
    vec![
        Box::new(EliminateIdentity),
        Box::new(FoldConstants),
        Box::new(FoldConvBn),
        Box::new(FuseConvRelu),
        Box::new(FuseLayerNorm),
        Box::new(FuseGelu),
        Box::new(DCE),
    ]
}

pub struct Pipeline {
    passes: Vec<Box<dyn Pass>>,
    max_iterations: usize,
}

impl Pipeline {
    pub fn new(passes: Vec<Box<dyn Pass>>, max_iterations: usize) -> Self {
        Self {
            passes,
            max_iterations,
        }
    }

    pub fn standard(max_iterations: usize) -> Self {
        Self::new(standard_passes(), max_iterations)
    }

    /// The passes named in `names`, run in that order. An empty list runs none.
    pub fn with_passes(names: &[&str], max_iterations: usize) -> Result<Self, String> {
        let passes = names
            .iter()
            .map(|&name| {
                standard_passes().into_iter().find(|p| p.name() == name).ok_or_else(|| {
                    let known: Vec<_> = standard_passes().iter().map(|p| p.name()).collect();
                    format!("unknown pass `{name}`, expected one of: {}", known.join(", "))
                })
            })
            .collect::<Result<_, _>>()?;
        Ok(Self::new(passes, max_iterations))
    }

    pub fn run(&self, g: &mut Graph) -> Report {
        let mut report = Report {
            nodes_before: g.node_count(),
            opset_before: g.opset,
            ..Default::default()
        };

        for it in 0..self.max_iterations {
            let mut changed = 0usize;
            for p in &self.passes {
                let n = p.run(g);
                if n > 0 {
                    *report.rewrites.entry(p.name()).or_default() += n;
                    changed += n;
                }
                if cfg!(debug_assertions) {
                    log::debug!(
                        "pass {} applied {} rewrites, graph now has {} nodes",
                        p.name(),
                        n,
                        g.node_count()
                    );
                    if let Err(errs) = g.validate() {
                        panic!("pass `{}` broke the graph:\n  {}", p.name(), errs.join("\n  "));
                    }
                }
            }
            if changed == 0 {
                report.iterations = it;
                break;
            }
            report.iterations = it + 1;
        }
        report.nodes_after = g.node_count();
        report.opset_after = g.opset;
        report
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_ir::{Attrs, OpType};

    /// `x -> Identity -> Relu -> y`.
    fn identity_relu() -> Graph {
        let mut graph = Graph::new();
        let [x, i, y] = ["x", "i", "y"].map(|name| graph.add_value(name));
        graph.inputs.push(x);
        graph.outputs.push(y);
        graph.add_node(OpType::Identity, "identity", vec![x], vec![i], Attrs::default());
        graph.add_node(OpType::Relu, "relu", vec![i], vec![y], Attrs::default());
        graph
    }

    #[test]
    fn runs_only_the_named_passes() {
        let mut graph = identity_relu();
        let report = Pipeline::with_passes(&["dce"], 10).unwrap().run(&mut graph);
        assert_eq!(report.nodes_after, 2);

        let report = Pipeline::with_passes(&["eliminate-identity", "dce"], 10).unwrap().run(&mut graph);
        assert_eq!(report.nodes_after, 1);
        assert_eq!(report.rewrites.get("eliminate-identity"), Some(&1));
    }

    #[test]
    fn runs_nothing_for_an_empty_list() {
        let mut graph = identity_relu();
        let report = Pipeline::with_passes(&[], 10).unwrap().run(&mut graph);
        assert_eq!((report.nodes_before, report.nodes_after, report.iterations), (2, 2, 0));
    }

    #[test]
    fn rejects_an_unknown_pass() {
        let err = Pipeline::with_passes(&["dce", "fuse-everything"], 10).err().unwrap();
        assert!(err.contains("`fuse-everything`") && err.contains("fold-conv-bn"), "{err}");
    }
}
