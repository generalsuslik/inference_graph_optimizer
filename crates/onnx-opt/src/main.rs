use std::path::PathBuf;

use anyhow::Result;
use clap::Parser;
use onnx_io::Model;
use onnx_passes::pipeline::Pipeline;

#[derive(Parser)]
#[command(version)]
struct Args {
    /// Model to optimize.
    input: PathBuf,

    /// Where to write the optimized model.
    #[arg(short, long)]
    output: PathBuf,

    /// Upper bound on pipeline iterations; it stops early once nothing changes.
    #[arg(long, default_value_t = 10)]
    max_iterations: usize,

    /// Passes to run, comma-separated and in the order given, instead of the standard pipeline.
    /// An empty list (`--passes ''`) runs none, which leaves an import/export round trip.
    #[arg(long, value_delimiter = ',')]
    passes: Option<Vec<String>>,
}

fn main() -> Result<()> {
    let args = Args::parse();

    let mut model = Model::load(&args.input)?;
    let pipeline = match &args.passes {
        Some(names) => {
            let names: Vec<&str> = names.iter().map(String::as_str).filter(|n| !n.is_empty()).collect();
            Pipeline::with_passes(&names, args.max_iterations).map_err(anyhow::Error::msg)?
        }
        None => Pipeline::standard(args.max_iterations),
    };
    let report = pipeline.run(&mut model.graph);
    model.save(&args.output)?;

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
    if let (Some(before), Some(after)) = (report.opset_before, report.opset_after)
        && before != after
    {
        println!("  default opset raised {before} -> {after}: the runtime must support opset {after}");
    }
    println!("wrote {}", args.output.display());
    Ok(())
}
