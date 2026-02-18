//! Performance statistics for FHE operations.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Per-operation statistics.
#[derive(Debug, Clone)]
pub struct OpStat {
    pub count: u64,
    pub total_duration: Duration,
}

#[derive(Debug, Clone, Default)]
pub struct Stats {
    ops: Arc<Mutex<HashMap<String, OpStat>>>,
}

impl Stats {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record(&self, op_name: &str, duration: Duration) {
        let mut guard = self.ops.lock().unwrap();
        let entry = guard.entry(op_name.to_string()).or_insert(OpStat {
            count: 0,
            total_duration: Duration::ZERO,
        });
        entry.count += 1;
        entry.total_duration += duration;
    }

    pub fn get(&self, op_name: &str) -> Option<OpStat> {
        let guard = self.ops.lock().unwrap();
        guard.get(op_name).cloned()
    }

    pub fn snapshot(&self) -> Vec<(String, OpStat)> {
        let guard = self.ops.lock().unwrap();
        let mut entries: Vec<_> = guard.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        entries.sort_by(|a, b| a.0.cmp(&b.0));
        entries
    }

    pub fn time_scope(&self, op_name: &'static str) -> ScopedTimer<'_> {
        ScopedTimer::new(self, op_name)
    }

    pub fn print_summary(&self) {
        let entries = self.snapshot();
        if entries.is_empty() {
            println!("[stats] No operations recorded.");
            return;
        }
        println!("\n{}", "=".repeat(70));
        println!(
            "{:<12} {:>8} {:>14} {:>14}",
            "Operation", "Count", "Total (ms)", "Avg (ms)"
        );
        println!("{}", "-".repeat(70));
        for (name, stat) in &entries {
            let total_ms = stat.total_duration.as_secs_f64() * 1000.0;
            let avg_ms = if stat.count > 0 {
                total_ms / stat.count as f64
            } else {
                0.0
            };
            println!(
                "{:<12} {:>8} {:>14.2} {:>14.2}",
                name, stat.count, total_ms, avg_ms
            );
        }
        println!("{}", "=".repeat(70));
    }
}

pub struct ScopedTimer<'a> {
    stats: &'a Stats,
    op_name: &'static str,
    start: Instant,
}

impl<'a> ScopedTimer<'a> {
    pub fn new(stats: &'a Stats, op_name: &'static str) -> Self {
        Self {
            stats,
            op_name,
            start: Instant::now(),
        }
    }
}

impl<'a> Drop for ScopedTimer<'a> {
    fn drop(&mut self) {
        self.stats.record(self.op_name, self.start.elapsed());
    }
}
