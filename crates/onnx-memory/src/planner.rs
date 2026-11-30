//! Aligned arena placement. Closed lifetimes forbid reusing an input for an output at its node.
use crate::MemoryReport;
use anyhow::{Context, Result, bail, ensure};
use onnx_ir::ValueId;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Strategy {
    Naive,
    FirstFit,
    BestFit,
}

impl std::str::FromStr for Strategy {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "naive" => Ok(Self::Naive),
            "first-fit" => Ok(Self::FirstFit),
            "best-fit" => Ok(Self::BestFit),
            _ => Err("expected naive, first-fit or best-fit".into()),
        }
    }
}
impl std::fmt::Display for Strategy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Naive => "naive",
            Self::FirstFit => "first-fit",
            Self::BestFit => "best-fit",
        })
    }
}

#[derive(Debug, Clone)]
pub struct Allocation {
    pub value: ValueId,
    pub first: usize,
    pub last: usize,
    pub offset: usize,
    pub size_bytes: usize,
    pub allocated_bytes: usize,
}

#[derive(Debug)]
pub struct Plan {
    pub strategy: Strategy,
    pub alignment: usize,
    pub arena_bytes: usize,
    pub allocations: Vec<Allocation>,
}

pub fn plan(report: &MemoryReport, strategy: Strategy, alignment: usize) -> Result<Plan> {
    ensure!(alignment.is_power_of_two(), "alignment must be a nonzero power of two");
    let mut indices: Vec<_> = (0..report.lifetimes.len()).collect();
    if strategy == Strategy::BestFit {
        indices.sort_by_key(|&i| {
            (
                std::cmp::Reverse(report.lifetimes[i].size_bytes),
                report.lifetimes[i].value,
            )
        });
    } else {
        indices.sort_by_key(|&i| (report.lifetimes[i].first, report.lifetimes[i].value));
    }
    let mut result = Plan {
        strategy,
        alignment,
        arena_bytes: 0,
        allocations: Vec::new(),
    };
    for i in indices {
        let t = &report.lifetimes[i];
        let allocated_bytes = t
            .size_bytes
            .checked_add(alignment - 1)
            .context("aligned tensor size overflows")?
            & !(alignment - 1);
        let offset = if allocated_bytes == 0 {
            0
        } else if strategy == Strategy::Naive {
            result.arena_bytes
        } else {
            let mut blocked: Vec<_> = result
                .allocations
                .iter()
                .filter(|a| a.allocated_bytes > 0 && a.first <= t.last && t.first <= a.last)
                .map(|a| (a.offset, a.offset + a.allocated_bytes))
                .collect();
            blocked.sort_unstable();
            let mut cursor = 0usize;
            let mut best = None;
            for (start, end) in blocked {
                let gap = start.saturating_sub(cursor);
                if gap >= allocated_bytes {
                    if strategy == Strategy::FirstFit {
                        best = Some((gap, cursor));
                        break;
                    }
                    if best.is_none_or(|(length, _)| gap < length) {
                        best = Some((gap, cursor));
                    }
                }
                cursor = cursor.max(end);
            }
            best.map_or(cursor, |(_, offset)| offset)
        };
        result.arena_bytes = result
            .arena_bytes
            .max(offset.checked_add(allocated_bytes).context("arena size overflows")?);
        result.allocations.push(Allocation {
            value: t.value,
            first: t.first,
            last: t.last,
            offset,
            size_bytes: t.size_bytes,
            allocated_bytes,
        });
    }
    result.allocations.sort_by_key(|a| a.value);
    result.validate()?;
    Ok(result)
}

impl Plan {
    /// Independent pairwise verification of every live tensor pair and every memory boundary.
    pub fn validate(&self) -> Result<()> {
        ensure!(self.alignment.is_power_of_two(), "invalid alignment");
        let mut seen = std::collections::HashSet::new();
        for (i, a) in self.allocations.iter().enumerate() {
            ensure!(seen.insert(a.value), "duplicate allocation for {:?}", a.value);
            ensure!(a.first <= a.last, "invalid lifetime");
            ensure!(
                a.offset % self.alignment == 0 && a.allocated_bytes % self.alignment == 0,
                "unaligned allocation"
            );
            ensure!(a.size_bytes <= a.allocated_bytes, "allocation is too small");
            let end = a
                .offset
                .checked_add(a.allocated_bytes)
                .context("allocation end overflows")?;
            ensure!(end <= self.arena_bytes, "allocation exceeds arena");
            for b in &self.allocations[..i] {
                if a.allocated_bytes == 0 || b.allocated_bytes == 0 || a.last < b.first || b.last < a.first {
                    continue;
                }
                let other_end = b
                    .offset
                    .checked_add(b.allocated_bytes)
                    .context("allocation end overflows")?;
                if a.offset < other_end && b.offset < end {
                    bail!("live allocations {:?} and {:?} overlap", a.value, b.value);
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Lifetime;
    fn report() -> MemoryReport {
        MemoryReport {
            order: vec![],
            live_bytes: vec![],
            no_reuse_bytes: 260,
            peak_live_bytes: 195,
            lifetimes: vec![
                Lifetime {
                    value: ValueId(0),
                    size_bytes: 65,
                    first: 0,
                    last: 1,
                },
                Lifetime {
                    value: ValueId(1),
                    size_bytes: 65,
                    first: 1,
                    last: 2,
                },
                Lifetime {
                    value: ValueId(2),
                    size_bytes: 65,
                    first: 2,
                    last: 3,
                },
                Lifetime {
                    value: ValueId(3),
                    size_bytes: 65,
                    first: 3,
                    last: 4,
                },
            ],
        }
    }
    #[test]
    fn reuses_only_after_the_inclusive_lifetime_ends() {
        for strategy in [Strategy::FirstFit, Strategy::BestFit] {
            let p = plan(&report(), strategy, 64).unwrap();
            assert_eq!(p.arena_bytes, 256);
            assert_eq!(p.allocations[0].offset, p.allocations[2].offset);
            assert_ne!(p.allocations[0].offset, p.allocations[1].offset);
        }
        assert_eq!(plan(&report(), Strategy::Naive, 64).unwrap().arena_bytes, 512);
    }
    #[test]
    fn validation_rejects_overlap_and_out_of_bounds() {
        let mut p = plan(&report(), Strategy::BestFit, 64).unwrap();
        p.allocations[1].offset = p.allocations[0].offset;
        assert!(p.validate().is_err());
        p.allocations[1].offset = 1024;
        assert!(p.validate().is_err());
    }
    #[test]
    fn rejects_alignment_and_overflow() {
        assert!(plan(&report(), Strategy::BestFit, 0).is_err());
        assert!(plan(&report(), Strategy::BestFit, 3).is_err());
        let mut r = report();
        r.lifetimes[0].size_bytes = usize::MAX;
        assert!(plan(&r, Strategy::BestFit, 64).is_err());
    }
    #[test]
    fn zero_sized_values_and_empty_graph_allocate_nothing() {
        let mut r = report();
        r.lifetimes.clear();
        assert_eq!(plan(&r, Strategy::BestFit, 64).unwrap().arena_bytes, 0);
        r.lifetimes.push(Lifetime {
            value: ValueId(9),
            size_bytes: 0,
            first: 0,
            last: 1,
        });
        assert_eq!(plan(&r, Strategy::BestFit, 64).unwrap().arena_bytes, 0);
    }
}
