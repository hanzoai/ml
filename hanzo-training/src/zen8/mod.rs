//! Pure-Rust Zen 8 execution primitives: zero-mmap safetensors expert streaming,
//! chunked nonlinear Titans/TTT-MLP fast-weight blocks, dual-mode NVFP4/MLX4 QAD
//! linear layers, memory telemetry, progress reporting, and fail-closed watchdogs.

pub mod expert_stream;
pub mod qad;
pub mod ttt;

pub use expert_stream::{
    read_exact_at, read_safetensors_header, write_safetensors_file, SafetensorsDtype,
    SafetensorsExpertStream, SafetensorsHeader, SafetensorsTensorInfo,
};
pub use qad::{
    int4_group_fake_quant, nvfp4_e2m1_fake_quant, qad_forward_kl_ce_loss, quantization_snr_db,
    DualModeQadLinear, QadConfig, QadLossConfig, QadLossOutput, QuantProfile, ScaleDtype,
    TokenClass,
};
pub use ttt::{
    FastWeightReceipt, LayerFastWeightState, TitansTttBlock, TttConfig, TttTelemetry,
    Zen8FastWeightState, FAST_WEIGHT_SCHEMA,
};

use hanzo_ml::{DType, Result, Tensor};
use serde::{Deserialize, Serialize};
use std::fmt::Write as _;
use std::time::{Duration, Instant};

/// Live process memory snapshot in GiB parsed from `/proc/self/smaps_rollup` on Linux.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MemorySnapshot {
    pub rss_gib: Option<f64>,
    pub swap_gib: Option<f64>,
    pub private_dirty_gib: Option<f64>,
    pub anonymous_gib: Option<f64>,
}

impl MemorySnapshot {
    /// Parse Linux `/proc/self/smaps_rollup` text into GiB fields (`kB / 1024^2`).
    pub fn parse_smaps_rollup(content: &str) -> Self {
        let mut snap = Self::default();
        for line in content.lines() {
            let mut parts = line.split_whitespace();
            let Some(key) = parts.next() else { continue };
            let Some(val_str) = parts.next() else {
                continue;
            };
            let Ok(kb) = val_str.parse::<f64>() else {
                continue;
            };
            let gib = (kb / (1024.0 * 1024.0) * 1000.0).round() / 1000.0;
            match key {
                "Rss:" => snap.rss_gib = Some(gib),
                "Swap:" => snap.swap_gib = Some(gib),
                "Private_Dirty:" => snap.private_dirty_gib = Some(gib),
                "Anonymous:" => snap.anonymous_gib = Some(gib),
                _ => {}
            }
        }
        snap
    }

    /// Capture the current process memory snapshot (empty fields off Linux).
    pub fn capture() -> Self {
        #[cfg(target_os = "linux")]
        {
            match std::fs::read_to_string("/proc/self/smaps_rollup") {
                Ok(text) => Self::parse_smaps_rollup(&text),
                Err(_) => Self::default(),
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            Self::default()
        }
    }
}

/// Structured progress record emitted per eval episode or training step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProgressReport {
    pub label: String,
    pub step: usize,
    pub total: usize,
    pub step_s: f64,
    pub elapsed_s: f64,
    pub eta_s: f64,
    pub detail: String,
    pub memory: MemorySnapshot,
}

impl ProgressReport {
    pub fn new(
        label: impl Into<String>,
        step: usize,
        total: usize,
        step_s: f64,
        elapsed_s: f64,
        detail: impl Into<String>,
        memory: MemorySnapshot,
    ) -> Self {
        let remaining = total.saturating_sub(step);
        let eta_s = if step > 0 {
            (elapsed_s / step as f64) * remaining as f64
        } else {
            0.0
        };
        Self {
            label: label.into(),
            step,
            total,
            step_s,
            elapsed_s,
            eta_s,
            detail: detail.into(),
            memory,
        }
    }

    pub fn format_line(&self) -> String {
        let mem = serde_json::to_string(&self.memory).unwrap_or_else(|_| "{}".to_string());
        let mut line = String::new();
        let _ = write!(
            line,
            "[zen8:{}] {}/{} step_s={:.3} elapsed_s={:.2} eta_s={:.2}",
            self.label, self.step, self.total, self.step_s, self.elapsed_s, self.eta_s
        );
        if !self.detail.is_empty() {
            let _ = write!(line, " {}", self.detail);
        }
        let _ = write!(line, " mem={mem}");
        line
    }
}

/// Format and emit a progress line to stderr, returning the structured report.
pub fn emit_progress(
    label: &str,
    step: usize,
    total: usize,
    step_s: f64,
    elapsed_s: f64,
    detail: &str,
    memory: MemorySnapshot,
) -> ProgressReport {
    let report = ProgressReport::new(label, step, total, step_s, elapsed_s, detail, memory);
    eprintln!("{}", report.format_line());
    report
}

/// Fail-closed per-step / per-episode elapsed-time watchdog.
#[derive(Debug, Clone)]
pub struct StepWatchdog {
    timeout: Option<Duration>,
    run_start: Instant,
    step_start: Instant,
}

impl StepWatchdog {
    pub fn new(timeout: Option<Duration>) -> Self {
        let now = Instant::now();
        Self {
            timeout: timeout.filter(|d| !d.is_zero()),
            run_start: now,
            step_start: now,
        }
    }

    pub fn begin_step(&mut self) {
        self.step_start = Instant::now();
    }

    pub fn elapsed_total(&self) -> Duration {
        self.run_start.elapsed()
    }

    /// Check the active step duration against `timeout`, returning `(step_duration, total_duration)`.
    pub fn check(&self, label: &str, step: usize, total: usize) -> Result<(Duration, Duration)> {
        let step_dur = self.step_start.elapsed();
        let total_dur = self.run_start.elapsed();
        if let Some(limit) = self.timeout {
            if step_dur > limit {
                hanzo_ml::bail!(
                    "zen8 watchdog timeout in {label} step {step}/{total}: {:.3}s > {:.3}s",
                    step_dur.as_secs_f64(),
                    limit.as_secs_f64()
                );
            }
        }
        Ok((step_dur, total_dur))
    }
}

/// Reject any parameter or module name containing `lora` (case-insensitive).
pub fn assert_zero_lora_names<'a>(names: impl IntoIterator<Item = &'a str>) -> Result<()> {
    for name in names {
        if name.to_ascii_lowercase().contains("lora") {
            hanzo_ml::bail!("zero-LoRA guard rejected parameter/module name: {name}");
        }
    }
    Ok(())
}

/// Compute global L2 norm of an arbitrary floating-point tensor in F32.
pub fn tensor_l2_norm(t: &Tensor) -> Result<f64> {
    let vals = t.detach().to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    let sq: f64 = vals.iter().map(|&v| (v as f64) * (v as f64)).sum();
    Ok(sq.sqrt())
}

/// Return `true` if any element in `t` is NaN or infinite.
pub fn has_non_finite(t: &Tensor) -> Result<bool> {
    let vals = t.detach().to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    Ok(vals.iter().any(|v| !v.is_finite()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn smaps_rollup_parsing_and_live_capture() {
        let sample = "\
55aa12000000-7ffc00000000 ---p 00000000 00:00 0 [rollup]
Rss:             2097152 kB
Pss:             1048576 kB
Private_Dirty:    524288 kB
Anonymous:        262144 kB
Swap:              65536 kB
";
        let snap = MemorySnapshot::parse_smaps_rollup(sample);
        assert_eq!(snap.rss_gib, Some(2.0));
        assert_eq!(snap.private_dirty_gib, Some(0.5));
        assert_eq!(snap.anonymous_gib, Some(0.25));
        assert_eq!(snap.swap_gib, Some(0.063));

        let live = MemorySnapshot::capture();
        #[cfg(target_os = "linux")]
        assert!(live.rss_gib.unwrap_or(0.0) > 0.0, "expected positive live RSS on Linux");
        let _ = live;
    }

    #[test]
    fn progress_eta_and_watchdog_timeout() {
        let rep = emit_progress(
            "eval",
            2,
            5,
            0.5,
            1.0,
            "loss=0.2500",
            MemorySnapshot::default(),
        );
        assert!((rep.eta_s - 1.5).abs() < 1e-9);
        assert!(rep.format_line().contains("[zen8:eval] 2/5"));
        assert!(rep.format_line().contains("loss=0.2500"));

        let mut ok_dog = StepWatchdog::new(Some(Duration::from_secs(5)));
        ok_dog.begin_step();
        assert!(ok_dog.check("train", 1, 4).is_ok());

        let mut expired = StepWatchdog::new(Some(Duration::from_millis(2)));
        expired.begin_step();
        thread::sleep(Duration::from_millis(10));
        let err = expired.check("train", 1, 4).unwrap_err();
        assert!(err.to_string().contains("timeout"), "unexpected error: {err}");

        let disabled = StepWatchdog::new(Some(Duration::ZERO));
        assert!(disabled.check("train", 1, 1).is_ok());
    }

    #[test]
    fn zero_lora_guard_rejects_lora_names() {
        assert!(assert_zero_lora_names(["layer.0.q_proj", "ttt.gamma_ttt"]).is_ok());
        assert!(assert_zero_lora_names(["model.layers.3.self_attn.q_proj.lora_A"]).is_err());
        assert!(assert_zero_lora_names(["LORA_adapter.weight"]).is_err());
    }
}
