use std::{
    collections::{BTreeSet, HashMap},
    fmt,
};

#[derive(Copy, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct NodeId(pub u32);

#[derive(Copy, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct ValueId(pub u32);

impl NodeId {
    fn idx(self) -> usize {
        self.0 as usize
    }
}

impl ValueId {
    fn idx(self) -> usize {
        self.0 as usize
    }
}

#[derive(Clone, Debug)]
pub struct Tensor {
    pub dims: Vec<usize>,
    pub data: Vec<f32>,
}

impl Tensor {
    pub fn new(dims: Vec<usize>, data: Vec<f32>) -> Self {
        assert_eq!(dims.iter().product::<usize>(), data.len(), "Data length does not match tensor dimensions");
        Tensor { dims, data }
    }

    pub fn filled(dims: Vec<usize>, value: f32) -> Self {
        let size = dims.iter().product();
        Tensor {
            dims,
            data: vec![value; size],
        }
    }

    pub fn numel(&self) -> usize {
        self.data.len()
    }

    pub fn zeros(dims: Vec<usize>) -> Self {
        let size = dims.iter().product();
        Tensor {
            dims,
            data: vec![0.0; size],
        }
    }
}

#[derive(Copy, Clone, PartialEq, Eq, Hash, Debug)]
pub enum ElemType {
    Float,
    Double,
    Float16,
    BFloat16,
    Int8,
    Int16,
    Int32,
    Int64,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
    Bool,
}

impl ElemType {
    /// Bytes per element.
    pub fn size(self) -> usize {
        match self {
            ElemType::Int8 | ElemType::UInt8 | ElemType::Bool => 1,
            ElemType::Float16 | ElemType::BFloat16 | ElemType::Int16 | ElemType::UInt16 => 2,
            ElemType::Float | ElemType::Int32 | ElemType::UInt32 => 4,
            ElemType::Double | ElemType::Int64 | ElemType::UInt64 => 8,
        }
    }
}

/// Static type of a value: its element type and every dimension.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct TensorType {
    pub elem: ElemType,
    pub dims: Vec<usize>,
}

impl TensorType {
    pub fn new(elem: ElemType, dims: Vec<usize>) -> Self {
        TensorType { elem, dims }
    }

    /// Bytes a tensor of this type occupies.
    pub fn size_bytes(&self) -> usize {
        self.dims.iter().product::<usize>() * self.elem.size()
    }
}

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum OpType {
    Conv,
    BatchNormalization,
    Relu,
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Sqrt,
    Erf,
    ReduceMean,
    Transpose,
    MatMul,
    Gemm,
    Identity,
    LayerNormalization,
    Gelu,
    // Result of a fusion pass; carries the same semantics as Conv followed by Relu.
    FusedConvRelu,
    Other(String),
}

impl fmt::Display for OpType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            OpType::Other(s) => write!(f, "{}", s),
            other => write!(f, "{:?}", other),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Attrs(pub HashMap<String, Attr>);

#[derive(Clone, Debug)]
pub enum Attr {
    Int(i64),
    Float(f32),
    String(String),
    Ints(Vec<i64>),
}

impl Attrs {
    pub fn get_float(&self, key: &str) -> Option<f32> {
        match self.0.get(key) {
            Some(Attr::Float(value)) => Some(*value),
            _ => None,
        }
    }

    pub fn get_int(&self, key: &str) -> Option<i64> {
        match self.0.get(key) {
            Some(Attr::Int(value)) => Some(*value),
            _ => None,
        }
    }

    pub fn get_string(&self, key: &str) -> Option<&str> {
        match self.0.get(key) {
            Some(Attr::String(value)) => Some(value),
            _ => None,
        }
    }

    pub fn get_ints(&self, key: &str) -> Option<&[i64]> {
        match self.0.get(key) {
            Some(Attr::Ints(values)) => Some(values),
            _ => None,
        }
    }

    pub fn with_float(mut self, key: &str, value: f32) -> Self {
        self.0.insert(key.to_string(), Attr::Float(value));
        self
    }

    pub fn with_int(mut self, key: &str, value: i64) -> Self {
        self.0.insert(key.to_string(), Attr::Int(value));
        self
    }

    pub fn with_ints(mut self, key: &str, values: Vec<i64>) -> Self {
        self.0.insert(key.to_string(), Attr::Ints(values));
        self
    }
}

#[derive(Clone, Debug)]
pub struct Node {
    pub op: OpType,
    pub name: String,
    pub inputs: Vec<ValueId>,
    pub outputs: Vec<ValueId>,
    pub attrs: Attrs,
}

#[derive(Clone, Debug)]
pub struct Value {
    pub name: String,
    pub producer: Option<NodeId>,
    pub consumers: Vec<NodeId>,
    /// Element type and shape, when the model declares them. Passes keep the values they do not
    /// remove (a fused node writes the value its subgraph wrote), so a declared type stays right.
    pub ty: Option<TensorType>,
}

#[derive(Default)]
pub struct Graph {
    nodes: Vec<Option<Node>>,
    values: Vec<Value>,
    initializers: HashMap<ValueId, Tensor>,
    pub inputs: Vec<ValueId>,
    pub outputs: Vec<ValueId>,
    /// Version of the default ONNX domain the graph is written against, or `None` when unknown
    /// (graphs built by hand). A pass that emits a newer op raises it.
    pub opset: Option<i64>,
}

impl Graph {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn validate(&self) -> Result<(), Vec<String>> {
        let mut errors = Vec::new();
        for (i, node_opt) in self.nodes.iter().enumerate() {
            if let Some(node) = node_opt {
                for &input in &node.inputs {
                    if input.idx() >= self.values.len() {
                        errors.push(format!(
                            "Node {} ({}) has input ValueId {} which is out of bounds",
                            i, node.name, input.0
                        ));
                    }
                }
                for &output in &node.outputs {
                    if output.idx() >= self.values.len() {
                        errors.push(format!(
                            "Node {} ({}) has output ValueId {} which is out of bounds",
                            i, node.name, output.0
                        ));
                    }
                }
            }
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }

    pub fn add_value(&mut self, name: impl Into<String>) -> ValueId {
        let id = ValueId(self.values.len() as u32);
        self.values.push(Value {
            name: name.into(),
            producer: None,
            consumers: Vec::new(),
            ty: None,
        });
        id
    }

    pub fn set_type(&mut self, id: ValueId, ty: TensorType) {
        self.values[id.idx()].ty = Some(ty);
    }

    pub fn add_initializer(&mut self, name: impl Into<String>, tensor: Tensor) -> ValueId {
        let id = self.add_value(name);
        self.initializers.insert(id, tensor);
        id
    }

    /// Makes an existing value a constant, keeping its name and consumers. A value is either
    /// computed or constant, so it must not have a producer any more.
    pub fn set_initializer(&mut self, id: ValueId, tensor: Tensor) {
        debug_assert!(self.values[id.idx()].producer.is_none(), "Value still has a producer");
        self.initializers.insert(id, tensor);
    }

    pub fn add_node(
        &mut self,
        op: OpType,
        name: impl Into<String>,
        inputs: Vec<ValueId>,
        outputs: Vec<ValueId>,
        attrs: Attrs,
    ) -> NodeId {
        let id = NodeId(self.nodes.len() as u32);
        for &v in &inputs {
            self.values[v.idx()].consumers.push(id);
        }
        for &v in &outputs {
            debug_assert!(self.values[v.idx()].producer.is_none(), "Value already has a producer");
            self.values[v.idx()].producer = Some(id);
        }
        self.nodes.push(Some(Node {
            op,
            name: name.into(),
            inputs,
            outputs,
            attrs,
        }));
        id
    }

    /// Returns the node at `id`, or `None` if it was never created or has been removed.
    pub fn node(&self, id: NodeId) -> Option<&Node> {
        self.nodes.get(id.idx())?.as_ref()
    }

    /// Iterates over the live nodes in creation order, skipping removed ones.
    pub fn nodes(&self) -> impl Iterator<Item = (NodeId, &Node)> {
        self.nodes
            .iter()
            .enumerate()
            .filter_map(|(i, node)| node.as_ref().map(|node| (NodeId(i as u32), node)))
    }

    /// Snapshots the live node ids, so a pass can mutate the graph while walking it.
    pub fn node_ids(&self) -> Vec<NodeId> {
        self.nodes().map(|(id, _)| id).collect()
    }

    /// Number of live nodes.
    pub fn node_count(&self) -> usize {
        self.nodes.iter().flatten().count()
    }

    /// Live nodes in an order where every producer comes before its consumers, or `None` if the
    /// graph has a cycle.
    ///
    /// Ties go to the lower [`NodeId`], so a graph that is already sorted keeps its order.
    pub fn topo_order(&self) -> Option<Vec<NodeId>> {
        let producer_of = |v: ValueId| self.value(v).and_then(|v| v.producer);
        let mut pending: HashMap<NodeId, usize> = self
            .nodes()
            .map(|(id, node)| (id, node.inputs.iter().filter(|&&v| producer_of(v).is_some()).count()))
            .collect();
        let mut ready: BTreeSet<NodeId> = pending.iter().filter(|&(_, &n)| n == 0).map(|(&id, _)| id).collect();

        let mut order = Vec::with_capacity(pending.len());
        while let Some(id) = ready.pop_first() {
            order.push(id);
            for &output in &self.node(id).expect("pending holds live nodes").outputs {
                // A consumer is listed once per input slot reading the value, matching the count above.
                for &consumer in &self.values[output.idx()].consumers {
                    let count = pending.get_mut(&consumer).expect("consumers are live nodes");
                    *count -= 1;
                    if *count == 0 {
                        ready.insert(consumer);
                    }
                }
            }
        }
        (order.len() == pending.len()).then_some(order)
    }

    pub fn value(&self, id: ValueId) -> Option<&Value> {
        self.values.get(id.idx())
    }

    pub fn values(&self) -> impl Iterator<Item = (ValueId, &Value)> {
        self.values
            .iter()
            .enumerate()
            .map(|(i, value)| (ValueId(i as u32), value))
    }

    /// Returns the constant backing `id`, if it is an initializer rather than a computed value.
    pub fn initializer(&self, id: ValueId) -> Option<&Tensor> {
        self.initializers.get(&id)
    }

    pub fn initializers(&self) -> impl Iterator<Item = (ValueId, &Tensor)> {
        self.initializers.iter().map(|(&id, tensor)| (id, tensor))
    }

    pub fn is_output(&self, id: ValueId) -> bool {
        self.outputs.contains(&id)
    }

    pub fn set_op(&mut self, node: NodeId, op: OpType) {
        if let Some(Some(n)) = self.nodes.get_mut(node.idx()) {
            n.op = op;
        }
    }

    pub fn attrs_mut(&mut self, node: NodeId) -> Option<&mut Attrs> {
        self.nodes.get_mut(node.idx())?.as_mut().map(|n| &mut n.attrs)
    }

    pub fn set_node_inputs(&mut self, node: NodeId, inputs: Vec<ValueId>) {
        let Some(Some(n)) = self.nodes.get_mut(node.idx()) else {
            return;
        };
        let old = std::mem::replace(&mut n.inputs, inputs.clone());
        for v in old {
            self.values[v.idx()].consumers.retain(|&c| c != node);
        }
        for v in inputs {
            self.values[v.idx()].consumers.push(node);
        }
    }

    /// Repoints `node` at a new output list, keeping the producer links in sync.
    ///
    /// Values dropped from the list lose their producer and become dangling; it is the
    /// caller's job to know they are dead.
    pub fn set_node_outputs(&mut self, node: NodeId, outputs: Vec<ValueId>) {
        let Some(Some(n)) = self.nodes.get_mut(node.idx()) else {
            return;
        };
        let old = std::mem::replace(&mut n.outputs, outputs.clone());
        for v in old {
            if self.values[v.idx()].producer == Some(node) {
                self.values[v.idx()].producer = None;
            }
        }
        for v in outputs {
            debug_assert!(
                self.values[v.idx()].producer.is_none_or(|p| p == node),
                "Value already has a different producer"
            );
            self.values[v.idx()].producer = Some(node);
        }
    }

    /// Removes `node`, unlinking it from the values it read and wrote.
    ///
    /// The slot is tombstoned rather than compacted, so every other [`NodeId`] stays valid.
    pub fn remove_node(&mut self, node: NodeId) -> Option<Node> {
        let removed = self.nodes.get_mut(node.idx())?.take()?;
        for &v in &removed.inputs {
            self.values[v.idx()].consumers.retain(|&c| c != node);
        }
        for &v in &removed.outputs {
            if self.values[v.idx()].producer == Some(node) {
                self.values[v.idx()].producer = None;
            }
        }
        Some(removed)
    }

    pub fn remote_initializer(&mut self, id: ValueId) -> Option<Tensor> {
        self.initializers.remove(&id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn relu(graph: &mut Graph, input: ValueId, output: ValueId) -> NodeId {
        graph.add_node(OpType::Relu, "relu", vec![input], vec![output], Attrs::default())
    }

    #[test]
    fn topo_order_puts_producers_first() {
        // x -> a -> y, with the consumer created before its producer.
        let mut graph = Graph::new();
        let [x, a, y] = ["x", "a", "y"].map(|name| graph.add_value(name));
        graph.inputs.push(x);
        let second = relu(&mut graph, a, y);
        let first = relu(&mut graph, x, a);

        assert_eq!(graph.topo_order(), Some(vec![first, second]));
    }

    #[test]
    fn topo_order_keeps_a_sorted_graph_as_is() {
        // Two independent chains, interleaved by creation order.
        let mut graph = Graph::new();
        let [x, a, b, c, d] = ["x", "a", "b", "c", "d"].map(|name| graph.add_value(name));
        let nodes = [relu(&mut graph, x, a), relu(&mut graph, x, b), relu(&mut graph, a, c), relu(&mut graph, b, d)];

        assert_eq!(graph.topo_order(), Some(nodes.to_vec()));
    }

    #[test]
    fn topo_order_skips_removed_nodes() {
        let mut graph = Graph::new();
        let [x, a, y] = ["x", "a", "y"].map(|name| graph.add_value(name));
        let first = relu(&mut graph, x, a);
        let second = relu(&mut graph, a, y);
        graph.remove_node(first);

        assert_eq!(graph.topo_order(), Some(vec![second]));
    }

    #[test]
    fn topo_order_rejects_a_cycle() {
        let mut graph = Graph::new();
        let [a, b] = ["a", "b"].map(|name| graph.add_value(name));
        relu(&mut graph, a, b);
        relu(&mut graph, b, a);

        assert_eq!(graph.topo_order(), None);
    }

    #[test]
    fn sizes_a_type_by_its_element() {
        assert_eq!(TensorType::new(ElemType::Float, vec![1, 128, 768]).size_bytes(), 393_216);
        assert_eq!(TensorType::new(ElemType::Int64, vec![2, 3]).size_bytes(), 48);
        assert_eq!(TensorType::new(ElemType::Bool, vec![]).size_bytes(), 1);
    }
}
