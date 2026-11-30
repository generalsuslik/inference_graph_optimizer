use anyhow::{Context, Result, ensure};
use clap::Parser;
use onnx_io::Model;
use onnx_memory::{MemoryReport, Plan, Strategy};
use onnx_passes::pipeline::Pipeline;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

#[derive(Parser)]
#[command(
    version,
    about = "Statically optimize ONNX inference graphs and plan activation memory."
)]
struct Args {
    /// ONNX model with immutable inference weights; at most 5000 nodes.
    input: PathBuf,
    /// Optimized model. Must differ from the input, including symlinks and hard links.
    #[arg(short, long)]
    output: PathBuf,
    /// Maximum fixed-point iterations (1..=1000).
    #[arg(long, default_value="10", value_parser=iterations)]
    max_iterations: usize,
    /// Comma-separated passes in execution order; '' selects only an import/export round trip.
    #[arg(long, value_delimiter = ',')]
    passes: Option<Vec<String>>,
    /// Print static activation, initializer and arena bytes before and after optimization.
    #[arg(long)]
    memory_report: bool,
    /// Write optimization statistics and available memory plans as JSON.
    #[arg(long)]
    report: Option<PathBuf>,
    /// Write the optimized graph's validated allocation plan as JSON (requires static shapes).
    #[arg(long)]
    memory_plan: Option<PathBuf>,
    /// Placement strategy: naive, first-fit, best-fit.
    #[arg(long, default_value = "best-fit")]
    memory_strategy: Strategy,
    /// Buffer alignment in bytes; a nonzero power of two.
    #[arg(long, default_value = "64")]
    alignment: usize,
    /// Print operator counts and number of intermediate values.
    #[arg(long)]
    stats: bool,
}
fn iterations(s: &str) -> std::result::Result<usize, String> {
    let n = s.parse::<usize>().map_err(|e| e.to_string())?;
    if (1..=1000).contains(&n) {
        Ok(n)
    } else {
        Err("iterations must be in 1..=1000".into())
    }
}
fn main() {
    if let Err(error) = execute() {
        eprintln!("error: {error:#}");
        std::process::exit(1);
    }
}
fn execute() -> Result<()> {
    let args = Args::parse();
    ensure!(
        args.alignment.is_power_of_two(),
        "alignment must be a nonzero power of two"
    );
    let mut destinations = vec![args.output.as_path()];
    destinations.extend(args.report.as_deref());
    destinations.extend(args.memory_plan.as_deref());
    for (i, &path) in destinations.iter().enumerate() {
        ensure!(
            !same_file(&args.input, path)?,
            "refusing to overwrite input model: {}",
            path.display()
        );
        for &other in &destinations[..i] {
            ensure!(!same_file(other, path)?, "output paths must be distinct");
        }
    }
    let metadata = fs::metadata(&args.input)
        .with_context(|| format!("cannot access {}", args.input.display()))?;
    ensure!(metadata.is_file(), "input must be a regular ONNX file");
    let size = metadata.len();
    ensure!(
        size <= 1024 * 1024 * 1024,
        "model exceeds the supported 1 GiB input limit"
    );
    let mut model = Model::load(&args.input)?;
    ensure!(
        model.graph.node_count() <= 5000,
        "model exceeds the supported 5000-node limit"
    );
    let before = stats(&model.graph);
    let want_memory = args.memory_report || args.report.is_some() || args.memory_plan.is_some();
    let memory_before = if want_memory {
        memory(&model, args.memory_strategy, args.alignment)
    } else {
        json!(null)
    };
    let pipeline = match &args.passes {
        Some(names) => Pipeline::with_passes(
            &names
                .iter()
                .map(String::as_str)
                .filter(|n| !n.is_empty())
                .collect::<Vec<_>>(),
            args.max_iterations,
        )
        .map_err(anyhow::Error::msg)?,
        None => Pipeline::standard(args.max_iterations),
    };
    let report = pipeline.run(&mut model.graph);
    let after = stats(&model.graph);
    let memory_after = if want_memory {
        memory(&model, args.memory_strategy, args.alignment)
    } else {
        json!(null)
    };
    if args.memory_plan.is_some() || args.memory_report {
        ensure!(
            memory_before["status"] == "available",
            "input memory analysis: {}",
            memory_before["reason"]
        );
        ensure!(
            memory_after["status"] == "available",
            "optimized memory analysis: {}",
            memory_after["reason"]
        );
    }
    let document = json!({"schema_version":1,"input":args.input,"output":args.output,
        "iterations":report.iterations,"rewrites":report.rewrites,
        "opset_before":report.opset_before,"opset_after":report.opset_after,
        "graph_before":before,"graph_after":after,"memory_before":memory_before,"memory_after":memory_after});
    // Stage every artifact before publishing any of them; failures leave the input untouched.
    let mut model_temp = tempfile::NamedTempFile::new_in(parent(&args.output))?;
    model.save(model_temp.path())?;
    let report_temp = if let Some(path) = &args.report {
        Some(stage_json(path, &document)?)
    } else {
        None
    };
    let plan_temp = if let Some(path) = &args.memory_plan {
        Some(stage_json(path, &memory_after["plan"])?)
    } else {
        None
    };
    model_temp.as_file_mut().sync_all()?;
    model_temp.persist(&args.output).map_err(|e| e.error)?;
    if let (Some(file), Some(path)) = (report_temp, args.report.as_ref()) {
        file.persist(path).map_err(|e| e.error)?;
    }
    if let (Some(file), Some(path)) = (plan_temp, args.memory_plan.as_ref()) {
        file.persist(path).map_err(|e| e.error)?;
    }
    println!(
        "{}: {} -> {} nodes in {} iteration(s)",
        args.input.display(),
        report.nodes_before,
        report.nodes_after,
        report.iterations
    );
    for (pass, count) in &report.rewrites {
        println!("  {pass:<20} {count}");
    }
    if report.opset_before != report.opset_after {
        eprintln!(
            "default opset raised {:?} -> {:?}",
            report.opset_before, report.opset_after
        );
    }
    if args.stats {
        println!("graph statistics: {}", serde_json::to_string_pretty(&after)?);
    }
    if args.memory_report {
        println!("memory (bytes; inputs, workspaces and aliasing excluded):");
        println!("  {:<28} {:>14} {:>14}", "", "input", "optimized");
        for key in ["no_reuse_bytes", "peak_live_bytes", "initializer_bytes"] {
            println!("  {key:<28} {:>14} {:>14}", memory_before[key], memory_after[key]);
        }
        println!(
            "  {:<28} {:>14} {:>14}",
            "arena_bytes", memory_before["plan"]["arena_bytes"], memory_after["plan"]["arena_bytes"]
        );
    }
    println!("wrote {}", args.output.display());
    Ok(())
}
fn stats(graph: &onnx_ir::Graph) -> Value {
    let mut operators = BTreeMap::new();
    for (_, node) in graph.nodes() {
        *operators.entry(node.op.to_string()).or_insert(0usize) += 1;
    }
    let intermediates = graph
        .nodes()
        .flat_map(|(_, n)| n.outputs.iter())
        .filter(|&&v| !graph.is_output(v) && graph.value(v).is_some_and(|x| !x.name.is_empty()))
        .count();
    json!({"nodes":graph.node_count(),"operators":operators,"intermediate_values":intermediates})
}
fn memory(model: &Model, strategy: Strategy, alignment: usize) -> Value {
    let calculate = || -> Result<Value> {
        let report = onnx_memory::analyze(&model.graph)?;
        let plan = onnx_memory::plan(&report, strategy, alignment)?;
        Ok(json!({"status":"available","no_reuse_bytes":report.no_reuse_bytes,
            "peak_live_bytes":report.peak_live_bytes,"initializer_bytes":model.initializer_bytes()?,
            "live_bytes":report.live_bytes,"plan":plan_json(model,&report,&plan)}))
    };
    calculate().unwrap_or_else(|e| json!({"status":"unavailable","reason":format!("{e:#}")}))
}
fn plan_json(model: &Model, report: &MemoryReport, plan: &Plan) -> Value {
    let allocations: Vec<_> = plan
        .allocations
        .iter()
        .map(|a| {
            let value = model.graph.value(a.value).expect("allocated value exists");
            json!({"value_id":a.value.0,"name":value.name,"offset":a.offset,"size_bytes":a.size_bytes,
            "allocated_bytes":a.allocated_bytes,"first":a.first,"last":a.last,
            "dtype":value.ty.as_ref().map(|t|format!("{:?}",t.elem)),"shape":value.ty.as_ref().map(|t|&t.dims)})
        })
        .collect();
    json!({"schema_version":1,"strategy":plan.strategy.to_string(),"alignment":plan.alignment,
        "arena_bytes":plan.arena_bytes,"peak_live_bytes":report.peak_live_bytes,
        "lifetime_endpoints":"inclusive","excludes":["inputs","initializers","kernel_workspaces"],
        "node_order":report.order.iter().map(|&id|model.graph.node(id).unwrap().name.clone()).collect::<Vec<_>>(),
        "allocations":allocations,"validated":true})
}
fn parent(path: &Path) -> &Path {
    path.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
}
fn stage_json(path: &Path, value: &Value) -> Result<tempfile::NamedTempFile> {
    use std::io::Write;
    let mut file = tempfile::NamedTempFile::new_in(parent(path))?;
    serde_json::to_writer_pretty(&mut file, value)?;
    writeln!(file)?;
    file.as_file_mut().sync_all()?;
    Ok(file)
}
fn same_file(a: &Path, b: &Path) -> Result<bool> {
    use std::os::unix::fs::MetadataExt;
    if let (Ok(x), Ok(y)) = (fs::metadata(a), fs::metadata(b))
        && x.dev() == y.dev() && x.ino() == y.ino() {
        return Ok(true);
    }
    let absolute = |p: &Path| -> Result<PathBuf> {
        if p.exists() {
            Ok(p.canonicalize()?)
        } else {
            Ok(parent(p)
                .canonicalize()?
                .join(p.file_name().context("file name is missing")?))
        }
    };
    Ok(absolute(a)? == absolute(b)?)
}
