use std::{
    fs,
    path::Path,
    process::{Command, Output},
};

use onnx_proto::{
    GraphProto, ModelProto, NodeProto, OperatorSetIdProto, TensorShapeProto, TypeProto,
    ValueInfoProto,
    tensor_shape_proto::{Dimension, dimension},
    type_proto,
};
use serde_json::Value;

fn info(name: &str) -> ValueInfoProto {
    ValueInfoProto {
        name: Some(name.into()),
        r#type: Some(TypeProto {
            value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                elem_type: Some(1),
                shape: Some(TensorShapeProto {
                    dim: vec![Dimension {
                        value: Some(dimension::Value::DimValue(4)),
                        ..Default::default()
                    }],
                }),
            })),
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn fixture(path: &Path, static_shapes: bool) {
    let model = ModelProto {
        ir_version: Some(8),
        opset_import: vec![OperatorSetIdProto {
            domain: Some(String::new()),
            version: Some(13),
        }],
        graph: Some(GraphProto {
            name: Some("memory-plan-test".into()),
            input: vec![info("x")],
            output: vec![info("y")],
            value_info: if static_shapes {
                ["a", "b", "c"].into_iter().map(info).collect()
            } else {
                vec![]
            },
            node: ["x", "a", "b", "c"]
                .into_iter()
                .zip(["a", "b", "c", "y"])
                .enumerate()
                .map(|(i, (input, output))| NodeProto {
                    name: Some(format!("relu{i}")),
                    op_type: Some("Relu".into()),
                    input: vec![input.into()],
                    output: vec![output.into()],
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        }),
        ..Default::default()
    };
    onnx_proto::save_model(path, &model).unwrap();
}

fn run(source: &Path, destination: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_onnx-opt"))
        .arg(source)
        .arg("-o")
        .arg(destination)
        .args(args)
        .output()
        .unwrap()
}

fn success(output: &Output) {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn json(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn bytes(value: &Value, field: &str) -> usize {
    value[field].as_u64().unwrap() as usize
}

fn validate_and_replay(model_path: &Path, plan: &Value) {
    let allocations = plan["allocations"].as_array().unwrap();
    let alignment = bytes(plan, "alignment");
    let arena_size = bytes(plan, "arena_bytes");
    for (i, a) in allocations.iter().enumerate() {
        let start = bytes(a, "offset");
        let end = start + bytes(a, "allocated_bytes");
        assert_eq!(start % alignment, 0);
        assert_eq!(bytes(a, "allocated_bytes") % alignment, 0);
        assert!(bytes(a, "size_bytes") <= bytes(a, "allocated_bytes"));
        assert!(end <= arena_size);
        for b in &allocations[..i] {
            assert_ne!(a["name"], b["name"]);
            let live =
                bytes(a, "first") <= bytes(b, "last") && bytes(b, "first") <= bytes(a, "last");
            let overlaps = start < bytes(b, "offset") + bytes(b, "allocated_bytes")
                && bytes(b, "offset") < end;
            assert!(
                !(live && overlaps),
                "overlapping live allocations: {a} and {b}"
            );
        }
    }
    let allocation = |name: &str| allocations.iter().find(|a| a["name"] == name).unwrap();
    let read = |arena: &[u8], name: &str| -> Vec<f32> {
        let a = allocation(name);
        let offset = bytes(a, "offset");
        arena[offset..offset + bytes(a, "size_bytes")]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect()
    };
    let mut arena = vec![0u8; arena_size];
    let model = onnx_proto::load_model(model_path).unwrap();
    let graph = model.graph.unwrap();
    assert_eq!(graph.node.len(), 4);
    assert_eq!(
        plan["node_order"].as_array().unwrap().len(),
        graph.node.len()
    );
    for (i, node) in graph.node.iter().enumerate() {
        assert_eq!(node.op_type.as_deref(), Some("Relu"));
        assert_eq!(plan["node_order"][i].as_str(), node.name.as_deref());
        let input = if node.input[0] == "x" {
            vec![-2.0_f32, -1.0, 1.0, 2.0]
        } else {
            read(&arena, &node.input[0])
        };
        let a = allocation(&node.output[0]);
        assert_eq!(bytes(a, "size_bytes"), 16);
        let offset = bytes(a, "offset");
        for (i, v) in input.into_iter().enumerate() {
            arena[offset + 4 * i..offset + 4 * i + 4].copy_from_slice(&v.max(0.0).to_le_bytes());
        }
    }
    assert_eq!(read(&arena, "y"), [0.0, 0.0, 1.0, 2.0]);
    assert_eq!(bytes(allocation("y"), "last"), graph.node.len());
}

#[test]
fn exports_and_executes_all_strategies_with_custom_alignment() {
    let directory = tempfile::tempdir().unwrap();
    let d = directory.path();
    let source = d.join("input.onnx");
    let destination = d.join("output.onnx");
    let plan = d.join("plan.json");
    let report = d.join("report.json");
    fixture(&source, true);
    let original = fs::read(&source).unwrap();
    let mut reference = None;
    for (strategy, arena) in [("naive", 128), ("first-fit", 64), ("best-fit", 64)] {
        let output = run(
            &source,
            &destination,
            &[
                "--passes",
                "",
                "--memory-plan",
                plan.to_str().unwrap(),
                "--report",
                report.to_str().unwrap(),
                "--memory-strategy",
                strategy,
                "--alignment",
                "32",
                "--memory-report",
            ],
        );
        success(&output);
        assert!(String::from_utf8_lossy(&output.stdout).contains("arena_bytes"));
        let p = json(&plan);
        assert_eq!(p["strategy"], strategy);
        assert_eq!(p["alignment"], 32);
        assert_eq!(p["arena_bytes"], arena);
        assert_eq!(p["validated"], true);
        assert_eq!(json(&report)["memory_after"]["plan"], p);
        validate_and_replay(&destination, &p);
        let model = fs::read(&destination).unwrap();
        if let Some(expected) = &reference {
            assert_eq!(expected, &model);
        } else {
            reference = Some(model);
        }
        assert_eq!(fs::read(&source).unwrap(), original);
    }
}

#[test]
fn reports_unknown_shapes_and_refuses_an_explicit_plan_without_replacing_files() {
    let directory = tempfile::tempdir().unwrap();
    let d = directory.path();
    let source = d.join("input.onnx");
    let destination = d.join("output.onnx");
    let plan = d.join("plan.json");
    let report = d.join("report.json");
    fixture(&source, false);
    success(&run(
        &source,
        &destination,
        &["--passes", "", "--report", report.to_str().unwrap()],
    ));
    let document = json(&report);
    assert_eq!(document["memory_after"]["status"], "unavailable");
    assert!(
        document["memory_after"]["reason"]
            .as_str()
            .unwrap()
            .contains("static tensor type")
    );
    fs::write(&destination, b"previous model").unwrap();
    fs::write(&plan, b"previous plan").unwrap();
    let output = run(
        &source,
        &destination,
        &["--passes", "", "--memory-plan", plan.to_str().unwrap()],
    );
    assert!(!output.status.success());
    assert_eq!(fs::read(&destination).unwrap(), b"previous model");
    assert_eq!(fs::read(&plan).unwrap(), b"previous plan");
}

#[test]
fn rejects_invalid_strategy_alignment_and_colliding_artifact_paths() {
    let directory = tempfile::tempdir().unwrap();
    let d = directory.path();
    let source = d.join("input.onnx");
    let destination = d.join("output.onnx");
    fixture(&source, true);
    let original = fs::read(&source).unwrap();
    fs::write(&destination, b"previous model").unwrap();
    let src = source.to_str().unwrap();
    let dst = destination.to_str().unwrap();
    for args in [
        vec!["--alignment", "0"],
        vec!["--alignment", "3"],
        vec!["--memory-strategy", "unknown"],
        vec!["--memory-plan", src],
        vec!["--report", src],
        vec!["--memory-plan", dst],
        vec!["--memory-plan", "shared.json", "--report", "shared.json"],
    ] {
        let output = run(&source, &destination, &args);
        assert!(!output.status.success(), "{args:?}");
        assert_eq!(fs::read(&source).unwrap(), original);
        assert_eq!(fs::read(&destination).unwrap(), b"previous model");
    }
    let alias = d.join("input-alias.onnx");
    fs::hard_link(&source, &alias).unwrap();
    assert!(
        !run(
            &source,
            &destination,
            &["--memory-plan", alias.to_str().unwrap()]
        )
        .status
        .success()
    );
    #[cfg(unix)]
    {
        let link = d.join("input-link.onnx");
        std::os::unix::fs::symlink(&source, &link).unwrap();
        assert!(
            !run(&source, &destination, &["--report", link.to_str().unwrap()])
                .status
                .success()
        );
    }
    assert_eq!(fs::read(&source).unwrap(), original);
    assert_eq!(fs::read(&destination).unwrap(), b"previous model");
}

#[test]
fn failed_artifact_staging_preserves_previous_model() {
    let directory = tempfile::tempdir().unwrap();
    let d = directory.path();
    let source = d.join("input.onnx");
    let destination = d.join("output.onnx");
    fixture(&source, true);
    fs::write(&destination, b"previous model").unwrap();
    let missing = d.join("missing-parent/file.json");
    for flag in ["--memory-plan", "--report"] {
        assert!(
            !run(&source, &destination, &[flag, missing.to_str().unwrap()])
                .status
                .success()
        );
        assert_eq!(fs::read(&destination).unwrap(), b"previous model");
    }
}
