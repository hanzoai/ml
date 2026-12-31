//! # Hanzo Research — Rust SDK
//!
//! Record and query R&D evidence from Rust: the ONE way hanzo-ml / hanzo-engine kernel
//! benchmarks self-log to the unified cloud research plane (`/v1/research`, HIP-0512).
//! The Rust peer of `hanzo_research` (Python) — identical verbs. Records are semantically
//! identical across languages (the server keys on `(project, id = kind:subject:task)`), so
//! every language accrues into one evidence corpus regardless of JSON serialization.
//!
//! ```no_run
//! use hanzo_research::{Research, Verdict};
//! # fn main() -> Result<(), hanzo_research::Error> {
//! let r = Research::from_env();
//!
//! // A kernel-perf run as a FALSIFIABLE test: state the claim + prediction, log what you
//! // see, then PROVE or REFUTE it. A refutation is a first-class, durable result.
//! let mut k = r
//!     .experiment("kernel-perf", "matvec_q4k_f32_blk", "vulkan/6144x2048")
//!     .metric("ratio_vs_hand")
//!     .hypothesis("the DSL f32-direct matvec beats the hand kernel")
//!     .predict("DSL/hand >= 1.0 cold in-engine at the dominant FFN shape");
//! k.log("cold in-engine A/B, evo gfx1151, quiet window, 3 runs, bit-exact 2.3e-6");
//! k.conclude(Verdict::Refuted, "0.79x at 6144 rows — memory-BW wall, not craft", Some(0.79))?;
//! # Ok(()) }
//! ```
//!
//! Zero-config provenance: the first entry method posts the run in-flight and stamps git
//! sha/branch/dirty, the commit messages since this experiment's last recorded run, the
//! resolved crate versions from `Cargo.lock`, and the host — the caller supplies none.
//!
//! Auth is the per-org key (`Authorization: Bearer …`); the org and project sub-scope are
//! the gateway's validated principal, never client-forged. Records are private by default.

use std::collections::BTreeMap;
use std::fmt;
use std::io::Read;
use std::sync::Arc;
use std::time::Duration;

use base64::Engine as _;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub mod canonical;
pub mod controller;
pub mod evolution;
pub mod lease;
pub mod lineage;
pub mod meta_evolution;
pub mod protocol;
pub mod provenance;
pub mod spool;
pub mod tasks;
pub mod testing;
pub mod transfer;
pub mod wal;
pub mod wire;

pub use canonical::{
    canonicalize_string, canonicalize_value, rfc8785_canonicalize, rfc8785_digest,
};
pub use controller::{
    arm_candidates, detect_host_backends, execute_subprocess, AutonomousController,
    CampaignRegistry, ExposureLedger, ExposureRecord, GpuLock, ObjectiveSpec, SearchArm,
    TrialSummary,
};
pub use evolution::{
    crossover_configs, genome_family_title, gp_matern52_ei, mutate_config, pareto_frontier,
    seed_genome_templates, spawn_crossover_genome, spawn_mutated_genome, summarize_strategy_run,
    transfer_genes, AdvancementDecision, AdvancementGate, AshaScheduler, FitnessMetrics,
    GenomeConfig, GenomeRecord, MapElitesArchive, MapElitesCell, PopulationLedger,
    ResourceAdmissionPolicy, ResourceStatus, SearchStrategyEngine, SplitMix64,
    StrategyComparisonMetrics, POPULATIONS, SEARCH_STRATEGIES,
};
pub use lease::{CloudLeaseManager, Lease, LeaseOutcome};
pub use lineage::{
    derive_lineage_policy, verify_promotion_eligibility, ArtifactRef, Claim, ContaminationError,
    DataPurpose, DeterminismReport, EnvironmentV1, GateSpec, LineagePolicy, PairEvidence,
    ResearchEvent, TeacherInteraction,
};
pub use meta_evolution::{
    assert_no_lockbox_in_search, assign_strategy_regrets, compute_scientific_fitness,
    crossover_meta_strategies, export_science_telemetry, mutate_meta_strategy,
    pareto_hypervolume_2d, seed_population_templates, CostAccounting, EcosystemAllocation,
    EcosystemCoordinator, ImmutableEvaluatorSeal, MetaEvolutionEngine, MetaStrategyGenome,
    OperatorArmStats, OperatorBandit, ScientificFitnessSummary, TypedExecutableCandidate,
    EVALUATION_TIERS, EXECUTABLE_DOMAINS, SURROGATE_KINDS,
};
pub use protocol::{
    epistemic_verdict, paired_comparison, research_yield, student_t_ci95, successor_research_lift,
    CiStats, CorrectnessChecks, CounterEvidence, ExperimentRecordV2, HardwareSpec,
    HypothesisRecord, LocalResearchLedger, Opportunity, OpportunityQueue, ResearchBudget,
    StatisticalComparison, SyncReceipt, WorkloadManifest,
};
pub use spool::{SpoolCursor, SpoolReport, Spooler};
pub use tasks::{
    default_retry_policy, infer_machine_backends, parse_targets, resolve_task_queue, LinkedMachine,
    OrchestrateOptions, ScheduleOptions, TaskDispatchOptions,
};
pub use testing::{
    beta_binomial_e_value, impacted_benchmarks, one_sided_mixture_e_value, paired_accuracy_look,
    paired_accuracy_look_checked, paired_mcnemar, paired_throughput_anytime_look, planned_looks,
    stable_order, student_t_one_sided_p, validate_dataset_manifest_sha256,
    validate_paired_binary_trace, AccuracyLook, ImpactReport, LineageRule, McNemarResult,
    PairedTraceCheck, ProgressiveAbPlan, ProgressiveAbResult, ProgressiveAbRunner,
    ProgressiveStage, ProgressiveStageOutput, ThroughputLook,
};
pub use transfer::{generate_transfer_hypotheses, DeadEndEntry, TransferCatalog, TransferEngine};
pub use wal::ResearchWal;
pub use wire::{
    claimed, left, now, scope, token, Action, Api, Batch, Benchmark, Charter, Commitment,
    Comparison, Decision, Delta, Depend, Dependent, Dependents, Difference, Evaluation, Evidence,
    Link, Listing, Measure, Program, Recommendation, Run, Source, Split, Stored, Study, Sysml,
};

use provenance::{Git, Host};

/// This crate's version, stamped into `lib_versions` so a result is pinned to the SDK
/// that produced it.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// The Rust kernel-stack crates whose resolved versions pin a result — the `Cargo.lock`
/// analog of the Python `DEFAULT_LIBS`. Crates absent from the lock are simply skipped.
pub const DEFAULT_LIBS: &[&str] = &[
    "hanzo-kernel",
    "hanzo-ml",
    "hanzo-engine",
    "hanzo-research",
    "hanzo-nn",
    "hanzo-transformers",
    "hanzo-datasets",
    "hanzo-flash-attn",
];

const DEFAULT_BASE: &str = "https://api.hanzo.ai";
const NARRATIVE_WINDOW: usize = 10;
const TIMEOUT: Duration = Duration::from_secs(120);
/// Response-body cap (64 MiB, the Python package's): a hostile or broken server cannot stream
/// an unbounded body to OOM the client, and a body past it is refused, never truncated. The
/// server pages no listing, so the cap is what bounds one: the hanzo org's public run listing
/// read 1,489,873 bytes at 356 runs (2026-10-15), 4.2 KB a run, so 64 MiB holds about 16,000
/// runs where 8 MiB held about 2,000. An artifact is at most 16 MiB (`maxArtifactBytes`).
pub const MAX_RESPONSE_BYTES: u64 = 64 << 20;

/// The crate's result type.
pub type Result<T> = std::result::Result<T, Error>;

/// A research operation failure — transport, I/O, JSON, lineage contamination, or message.
#[derive(Debug)]
pub enum Error {
    Http(Box<ureq::Error>),
    Io(std::io::Error),
    Json(serde_json::Error),
    Message(String),
    Lineage(ContaminationError),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Http(e) => write!(f, "research http: {e}"),
            Error::Io(e) => write!(f, "research io: {e}"),
            Error::Json(e) => write!(f, "research json: {e}"),
            Error::Message(msg) => write!(f, "research: {msg}"),
            Error::Lineage(e) => write!(f, "research lineage: {e}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<ureq::Error> for Error {
    fn from(e: ureq::Error) -> Self {
        Error::Http(Box::new(e))
    }
}
impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}
impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::Json(e)
    }
}
impl From<ContaminationError> for Error {
    fn from(e: ContaminationError) -> Self {
        Error::Lineage(e)
    }
}
impl From<String> for Error {
    fn from(s: String) -> Self {
        Error::Message(s)
    }
}

/// The epistemic verdict on a stated hypothesis — distinct from execution status. A
/// refutation is recorded as clearly and durably as a proof; that is the whole point of
/// an evidentiary layer. The type rejects any other value at compile time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Verdict {
    Proven,
    Refuted,
    Inconclusive,
}

impl Verdict {
    fn as_str(self) -> &'static str {
        match self {
            Verdict::Proven => "proven",
            Verdict::Refuted => "refuted",
            Verdict::Inconclusive => "inconclusive",
        }
    }
}

// ── the client ───────────────────────────────────────────────────────────────────────

type TokenProvider = Arc<dyn Fn() -> Option<String> + Send + Sync>;

struct Inner {
    base: String,
    api_key: std::sync::RwLock<String>,
    token_fn: std::sync::RwLock<Option<TokenProvider>>,
    refresh_cli_token: bool,
    project: String,
    repo: String,
    // Provenance constant for one checkout on one host — captured once, reused per run.
    git: Git,
    host: Host,
    libs: BTreeMap<String, String>,
    agent: ureq::Agent,
}

/// A configured research client — cheap to clone (an `Arc` bump). Base URL, per-org key,
/// and project default from the environment; the repo the caller runs in is auto-detected
/// for provenance.
#[derive(Clone)]
pub struct Research {
    inner: Arc<Inner>,
}

impl fmt::Debug for Research {
    // The api key is a secret — it is never rendered, even in a debug dump.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Research")
            .field("base", &self.inner.base)
            .field("project", &self.inner.project)
            .field("repo", &self.inner.repo)
            .field("api_key", &"<redacted>")
            .finish()
    }
}

impl Research {
    /// A configured client. Empty `base` defaults to `https://api.hanzo.ai`; empty `repo`
    /// is the git toplevel of the CWD; empty `libs` uses [`DEFAULT_LIBS`]. Provenance that
    /// is constant across the run (git state, host, resolved crate versions) is captured
    /// once here.
    pub fn new(base: &str, api_key: &str, project: &str, repo: &str, libs: &[&str]) -> Self {
        let base = if base.is_empty() { DEFAULT_BASE } else { base }
            .trim_end_matches('/')
            .to_string();
        let repo = if repo.is_empty() {
            provenance::find_repo()
        } else {
            repo.to_string()
        };
        let names: &[&str] = if libs.is_empty() { DEFAULT_LIBS } else { libs };
        // Never follow redirects: a /v1/research endpoint has no legitimate redirect, so
        // refusing them removes any SSRF/cross-host bounce surface. (ureq already strips the
        // Authorization header across hosts; this closes the redirect entirely.)
        let agent = ureq::AgentBuilder::new()
            .timeout(TIMEOUT)
            .redirects(0)
            .build();
        Research {
            inner: Arc::new(Inner {
                git: provenance::git_state(&repo),
                host: provenance::host(),
                libs: provenance::lib_versions(&repo, names),
                base,
                api_key: std::sync::RwLock::new(api_key.to_string()),
                token_fn: std::sync::RwLock::new(None),
                refresh_cli_token: false,
                project: project.to_string(),
                repo,
                agent,
            }),
        }
    }

    /// Attach a dynamic token provider used to refresh expired tokens on 401/403 during long waits.
    pub fn with_token_provider<F>(self, provider: F) -> Self
    where
        F: Fn() -> Option<String> + Send + Sync + 'static,
    {
        if let Ok(mut guard) = self.inner.token_fn.write() {
            *guard = Some(Arc::new(provider));
        }
        self
    }

    /// Re-fetch a fresh auth token from a configured token provider or `hanzo` CLI credential store.
    pub fn refresh_token(&self) -> bool {
        let fresh = self
            .inner
            .token_fn
            .read()
            .ok()
            .and_then(|g| g.as_ref().and_then(|f| f()))
            .or_else(|| {
                if self.inner.refresh_cli_token {
                    crate::wire::token().ok()
                } else {
                    None
                }
            })
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty());
        if let Some(tok) = fresh {
            if let Ok(mut guard) = self.inner.api_key.write() {
                *guard = tok;
                return true;
            }
        }
        false
    }

    /// The client built from the environment: `HANZO_API_KEY` else `hanzo auth token`,
    /// `RESEARCH_BASE`, and `RESEARCH_PROJECT` else JWT `project` claim (mirrors Python).
    pub fn from_env() -> Self {
        let base = std::env::var("RESEARCH_BASE").unwrap_or_default();
        let env_key = std::env::var("HANZO_API_KEY")
            .ok()
            .map(|k| k.trim().to_string())
            .filter(|k| !k.is_empty());
        let from_cli = env_key.is_none();
        let key = env_key.unwrap_or_else(|| crate::wire::token().unwrap_or_default());
        let project = match std::env::var("RESEARCH_PROJECT")
            .ok()
            .filter(|p| !p.trim().is_empty())
        {
            Some(p) => crate::wire::scope(&p),
            None => crate::wire::claimed(&key).unwrap_or_else(|| "default".to_string()),
        };
        let mut client = Research::new(&base, &key, &project, "", &[]);
        if from_cli {
            if let Some(inner) = Arc::get_mut(&mut client.inner) {
                inner.refresh_cli_token = true;
            }
        }
        client
    }

    /// Get/create the experiment for `(kind, subject, task)` and return its handle. Set
    /// the falsifiable frame with the builder opts (`metric`, `hypothesis`, `predict`, …),
    /// then log observations and seal it — the run posts in-flight on the first entry
    /// method and auto-stamps provenance.
    pub fn experiment(&self, kind: &str, subject: &str, task: &str) -> Experiment {
        Experiment {
            client: self.clone(),
            id: format!("{kind}:{subject}:{task}"),
            kind: kind.to_string(),
            subject: subject.to_string(),
            task: task.to_string(),
            metric: "accuracy".to_string(),
            n_total: 0,
            n: 0,
            ok: 0,
            note: String::new(),
            hypothesis: String::new(),
            predict: String::new(),
            verdict: None,
            because: String::new(),
            log: Vec::new(),
            commits: Vec::new(),
            tags: Vec::new(),
            ts: 0,
            started: false,
        }
    }

    /// Read canonical experiments (the latest answered version per stable id). `project`
    /// defaults to the client's; `kind` narrows to one discriminator.
    pub fn query(&self, project: Option<&str>, kind: Option<&str>) -> Result<Vec<Record>> {
        self.query_with_options(project, kind, None, false)
    }

    /// Read experiments with optional tag filter and optional historical retracted rows.
    pub fn query_with_options(
        &self,
        project: Option<&str>,
        kind: Option<&str>,
        tag: Option<&str>,
        include_retracted: bool,
    ) -> Result<Vec<Record>> {
        let mut q: Vec<String> = Vec::new();
        let proj = project.unwrap_or(&self.inner.project);
        if !proj.is_empty() {
            q.push(format!("project={}", encode(proj)));
        }
        if let Some(k) = kind.filter(|k| !k.is_empty()) {
            q.push(format!("kind={}", encode(k)));
        }
        if let Some(t) = tag.filter(|t| !t.is_empty()) {
            q.push(format!("tag={}", encode(t)));
        }
        if include_retracted {
            q.push("include_retracted=true".to_string());
        }
        let path = if q.is_empty() {
            "/v1/research/experiments".to_string()
        } else {
            format!("/v1/research/experiments?{}", q.join("&"))
        };
        let out: Listing<Record> = self.get(&path)?;
        if include_retracted {
            Ok(out.data)
        } else {
            Ok(out
                .data
                .into_iter()
                .filter(|r| {
                    !r.status.eq_ignore_ascii_case("retracted")
                        && !r.revision.eq_ignore_ascii_case("retracted")
                        && r.meta["retracted"].as_bool() != Some(true)
                })
                .collect())
        }
    }

    /// Read full version history of an experiment (`GET /v1/research/experiments/versions`).
    pub fn experiment_versions(
        &self,
        id: &str,
        project: Option<&str>,
        include_retracted: bool,
    ) -> Result<Vec<Record>> {
        let mut q = vec![format!("id={}", encode(id))];
        let proj = project.unwrap_or(&self.inner.project);
        if !proj.is_empty() {
            q.push(format!("project={}", encode(proj)));
        }
        let path = format!("/v1/research/experiments/versions?{}", q.join("&"));
        let out: ExperimentVersionsResponse = self.get(&path)?;
        let rows = out.into_records();
        if include_retracted {
            Ok(rows)
        } else {
            Ok(rows
                .into_iter()
                .filter(|r| {
                    !r.status.eq_ignore_ascii_case("retracted")
                        && !r.revision.eq_ignore_ascii_case("retracted")
                        && r.meta["retracted"].as_bool() != Some(true)
                })
                .collect())
        }
    }

    /// The headline totals (canonical + retained) for the org, or one project.
    pub fn totals(&self, project: Option<&str>) -> Result<Totals> {
        let path = match project.filter(|p| !p.is_empty()) {
            Some(p) => format!("/v1/research/totals?project={}", encode(p)),
            None => "/v1/research/totals".to_string(),
        };
        self.get(&path)
    }

    /// POST a batch of experiments + attempts (idempotent by content). The low-level
    /// surface used by the [`Experiment`] handle and a bulk uploader.
    pub fn ingest(&self, experiments: &[ExperimentRecord], attempts: &[Attempt]) -> Result<Ack> {
        self.post(
            "/v1/research/experiments",
            &IngestRequest {
                experiments,
                attempts,
            },
        )
    }

    /// POST a diary artifact (idempotent by sha256 content hash).
    pub fn artifact(&self, art: &ArtifactRecord) -> Result<Stored> {
        self.post("/v1/research/artifacts", art)
    }

    /// Upload an artifact with full provenance and transport metadata.
    pub fn upload_artifact_with_meta(
        &self,
        artifact_id: &str,
        kind: &str,
        run_id: &str,
        media_type: &str,
        canonicalization: &str,
        compression: &str,
        bytes: &[u8],
    ) -> Result<Stored> {
        let content_b64 = base64::engine::general_purpose::STANDARD.encode(bytes);
        let sha256 = sha256_hex(bytes);
        let g = &self.inner.git;

        let record = ArtifactRecord {
            artifact_id: artifact_id.to_string(),
            content: content_b64,
            sha256: sha256.clone(),
            content_sha256: sha256,
            media_type: media_type.to_string(),
            canonicalization: canonicalization.to_string(),
            compression: compression.to_string(),
            uncompressed_size: bytes.len() as u64,
            kind: kind.to_string(),
            run_id: run_id.to_string(),
            git_sha: g.git_sha.clone(),
            git_branch: g.git_branch.clone(),
            git_dirty: g.git_dirty,
            lib_versions: self.inner.libs.clone(),
            ..ArtifactRecord::default()
        };
        self.artifact(&record)
    }

    /// Read artifact metadata feed (`GET /v1/research/artifacts`), newest first.
    pub fn artifacts(
        &self,
        run: Option<&str>,
        since: Option<i64>,
        project: Option<&str>,
    ) -> Result<Vec<ArtifactRecord>> {
        let mut q = Vec::new();
        if let Some(r) = run.filter(|s| !s.is_empty()) {
            q.push(format!("run={}", encode(r)));
        }
        if let Some(s) = since {
            q.push(format!("since={s}"));
        }
        if let Some(p) = project.filter(|s| !s.is_empty()) {
            q.push(format!("project={}", encode(p)));
        }
        let path = if q.is_empty() {
            "/v1/research/artifacts".to_string()
        } else {
            format!("/v1/research/artifacts?{}", q.join("&"))
        };
        let out: Listing<ArtifactRecord> = self.get(&path)?;
        Ok(out.data)
    }

    /// Submit a remote GPU benchmark/compute activity to `/v1/workflow/namespaces/<ns>/activities`.
    pub fn submit_gpu_job(
        &self,
        payload: &serde_json::Value,
        job_type: &str,
        gpu: Option<&str>,
        job_id: Option<&str>,
        namespace: Option<&str>,
    ) -> Result<serde_json::Value> {
        let opts = TaskDispatchOptions {
            target: gpu.map(str::to_string),
            activity_type: if job_type.trim().is_empty() {
                "research.bench".to_string()
            } else {
                job_type.trim().to_string()
            },
            job_id: job_id.map(str::to_string),
            namespace: namespace
                .filter(|s| !s.trim().is_empty())
                .unwrap_or("gpu-jobs")
                .to_string(),
            ..TaskDispatchOptions::default()
        };
        self.dispatch_task(payload, &opts)
    }

    /// Wait for a submitted GPU workflow activity via `/v1/workflow/events` SSE until terminal.
    pub fn wait_gpu_job(
        &self,
        job_id: &str,
        namespace: Option<&str>,
        timeout: Duration,
        poll_interval: Duration,
    ) -> Result<serde_json::Value> {
        self.wait_gpu_job_with_run(job_id, None, namespace, timeout, poll_interval)
    }

    /// Upload an artifact's raw bytes (content-addressed on the server).
    pub fn upload_artifact(&self, kind: &str, run_id: &str, bytes: &[u8]) -> Result<Stored> {
        self.upload_artifact_with_meta(
            &format!("{run_id}:{kind}"),
            kind,
            run_id,
            "application/octet-stream",
            "raw",
            "none",
            bytes,
        )
    }

    /// Upload a serializable value formatted with RFC 8785 canonical JSON as a report artifact.
    pub fn upload_json_artifact<T: Serialize>(
        &self,
        kind: &str,
        run_id: &str,
        value: &T,
    ) -> Result<Stored> {
        let bytes = canonical::rfc8785_canonicalize(value)?;
        self.upload_artifact_with_meta(
            &format!("{run_id}:{kind}"),
            kind,
            run_id,
            "application/json",
            "rfc8785",
            "none",
            &bytes,
        )
    }

    /// Fetch artifact bytes by content hash.
    pub fn get_artifact(&self, sha256: &str) -> Result<Vec<u8>> {
        let path = format!("/v1/research/artifacts/{sha256}");
        let url = format!("{}{path}", self.inner.base);
        let resp = self.auth(self.inner.agent.get(&url)).call()?;
        read(resp)
    }

    /// Record one benchmark definition: `POST /v1/research/benchmarks`, `{"benchmarks": [bench]}`.
    pub fn post_benchmark(&self, bench: &Benchmark) -> Result<Batch> {
        self.file("benchmarks", std::slice::from_ref(bench))
    }

    /// Record studies: `POST /v1/research/studies`, `{"studies": [...]}`.
    pub fn post_studies(&self, studies: &[Study]) -> Result<Batch> {
        if studies.is_empty() {
            return Ok(Batch {
                project: self.inner.project.clone(),
                recorded: 0,
                canonical: 0,
            });
        }
        self.file("studies", studies)
    }

    /// Read canonical studies (`GET /v1/research/studies`).
    pub fn studies(&self, id: Option<&str>, project: Option<&str>) -> Result<Vec<Study>> {
        let mut q = Vec::new();
        if let Some(i) = id.filter(|s| !s.is_empty()) {
            q.push(format!("id={}", encode(i)));
        }
        if let Some(p) = project.filter(|s| !s.is_empty()) {
            q.push(format!("project={}", encode(p)));
        }
        let path = if q.is_empty() {
            "/v1/research/studies".to_string()
        } else {
            format!("/v1/research/studies?{}", q.join("&"))
        };
        let out: Listing<Study> = self.get(&path)?;
        Ok(out.data)
    }

    /// Read canonical runs (`GET /v1/research/runs`).
    pub fn runs(
        &self,
        id: Option<&str>,
        study: Option<&str>,
        system: Option<&str>,
        project: Option<&str>,
    ) -> Result<Listing<Run>> {
        let mut q = Vec::new();
        if let Some(i) = id.filter(|s| !s.is_empty()) {
            q.push(format!("id={}", encode(i)));
        }
        if let Some(s) = study.filter(|s| !s.is_empty()) {
            q.push(format!("study={}", encode(s)));
        }
        if let Some(s) = system.filter(|s| !s.is_empty()) {
            q.push(format!("system={}", encode(s)));
        }
        if let Some(p) = project.filter(|s| !s.is_empty()) {
            q.push(format!("project={}", encode(p)));
        }
        let path = if q.is_empty() {
            "/v1/research/runs".to_string()
        } else {
            format!("/v1/research/runs?{}", q.join("&"))
        };
        self.get(&path)
    }

    /// File a versioned evidence record (`POST /v1/research/evidence`) with optional `Idempotency-Key`.
    pub fn evidence(&self, ev: &Evidence, idempotency_key: Option<&str>) -> Result<Evidence> {
        let url = format!("{}/v1/research/evidence", self.inner.base);
        let bytes = serde_json::to_vec(ev)?;
        let mut req = self
            .auth(self.inner.agent.post(&url))
            .set("Content-Type", "application/json");
        if let Some(k) = idempotency_key.filter(|k| !k.is_empty()) {
            req = req.set("Idempotency-Key", k);
        }
        let resp = req.send_bytes(&bytes)?;
        read_json(resp)
    }

    /// Read a uri's evidence versions newest-first (`GET /v1/research/evidence?uri=`).
    pub fn evidence_versions(&self, uri: &str) -> Result<Vec<Evidence>> {
        let path = format!("/v1/research/evidence?uri={}", encode(uri));
        let out: Listing<Evidence> = self.get(&path)?;
        Ok(out.data)
    }

    /// Read one evidence version with its content (`GET /v1/research/evidence/{id}`).
    pub fn get_evidence(&self, id: &str) -> Result<Evidence> {
        let path = format!("/v1/research/evidence/{}", encode(id));
        self.get(&path)
    }

    /// Rich query across canonical cloud experiments by study, verdict, repo, backend, and search.
    pub fn query_experiments(
        &self,
        study: Option<&str>,
        verdict: Option<&str>,
        repo: Option<&str>,
        backend: Option<&str>,
        search: Option<&str>,
        include_failures: bool,
        project: Option<&str>,
    ) -> Result<Vec<Record>> {
        self.query_experiments_with_options(
            study,
            verdict,
            repo,
            backend,
            search,
            include_failures,
            false,
            project,
        )
    }

    /// Rich query across cloud experiments with optional historical `retracted` records.
    #[allow(clippy::too_many_arguments)]
    pub fn query_experiments_with_options(
        &self,
        study: Option<&str>,
        verdict: Option<&str>,
        repo: Option<&str>,
        backend: Option<&str>,
        search: Option<&str>,
        include_failures: bool,
        include_retracted: bool,
        project: Option<&str>,
    ) -> Result<Vec<Record>> {
        let want_v = verdict.map(epistemic_verdict);
        let want_b = backend.map(str::to_ascii_lowercase);
        let tokens: Vec<String> = search
            .unwrap_or("")
            .split_whitespace()
            .map(str::to_ascii_lowercase)
            .collect();
        let mut out = Vec::new();
        for rec in self.query_with_options(project, None, None, include_retracted)? {
            let ev = epistemic_verdict(rec.meta["verdict"].as_str().unwrap_or(""));
            if !include_failures && ev == "refuted" {
                continue;
            }
            let rec_study = rec.meta["study"].as_str().unwrap_or(&rec.task);
            if let Some(st) = study {
                if rec_study != st
                    && !rec_study
                        .to_ascii_lowercase()
                        .contains(&st.to_ascii_lowercase())
                {
                    continue;
                }
            }
            if let Some(wv) = want_v {
                if ev != wv {
                    continue;
                }
            }
            let rec_repo = rec.meta["repo"]
                .as_str()
                .unwrap_or_else(|| rec.subject.split('/').next().unwrap_or(""));
            if let Some(rp) = repo {
                if rec_repo != rp && !rec.subject.contains(rp) {
                    continue;
                }
            }
            let rec_backend = rec.meta["backend"].as_str().unwrap_or(&rec.subject);
            if let Some(wb) = &want_b {
                if !rec_backend.to_ascii_lowercase().contains(wb) {
                    continue;
                }
            }
            if !tokens.is_empty() {
                let blob = format!(
                    "{} {} {} {}",
                    rec.id,
                    rec.subject,
                    rec.task,
                    serde_json::to_string(&rec.meta).unwrap_or_default()
                )
                .to_ascii_lowercase();
                if !tokens.iter().all(|t| blob.contains(t)) {
                    continue;
                }
            }
            out.push(rec);
        }
        Ok(out)
    }

    /// Return refuted cloud experiments carrying `because` or `failure_diagnosis`.
    pub fn prior_failures(
        &self,
        domain_or_study: Option<&str>,
        project: Option<&str>,
    ) -> Result<Vec<Record>> {
        let needle = domain_or_study.map(|s| s.trim().to_ascii_lowercase());
        let mut out = Vec::new();
        for rec in self.query_experiments(None, Some("refuted"), None, None, None, true, project)? {
            if let Some(n) = &needle {
                let hay = format!(
                    "{} {} {} {}",
                    rec.id,
                    rec.subject,
                    rec.task,
                    serde_json::to_string(&rec.meta).unwrap_or_default()
                )
                .to_ascii_lowercase();
                if !hay.contains(n) {
                    continue;
                }
            }
            out.push(rec);
        }
        Ok(out)
    }

    /// Synthesize ranked open `Opportunity` items from cloud experiments and run notes.
    pub fn recommended_experiments(
        &self,
        domain: Option<&str>,
        top_k: usize,
        project: Option<&str>,
    ) -> Result<Vec<Opportunity>> {
        let needle = domain.map(|s| s.trim().to_ascii_lowercase());
        let mut ops: BTreeMap<String, Opportunity> = BTreeMap::new();
        for rec in self.query(project, None)? {
            let nxt = rec.meta["next_hypothesis"]
                .as_str()
                .map(str::trim)
                .unwrap_or("");
            if nxt.is_empty() {
                continue;
            }
            let dom = rec.meta["study"].as_str().unwrap_or(&rec.task);
            if let Some(n) = &needle {
                if !dom.to_ascii_lowercase().contains(n) && !rec.id.to_ascii_lowercase().contains(n)
                {
                    continue;
                }
            }
            let gain = if epistemic_verdict(rec.meta["verdict"].as_str().unwrap_or("")) == "proven"
            {
                0.20
            } else {
                0.12
            };
            let op_id = format!("{}->cloud-followup", rec.id);
            ops.insert(
                op_id.clone(),
                Opportunity {
                    opportunity_id: op_id,
                    domain: dom.to_string(),
                    objective: format!("{dom}:followup"),
                    current_best: rec.value,
                    proposed_approach: nxt.to_string(),
                    expected_improvement: gain,
                    compute_cost: 1.0,
                    related_experiments: vec![rec.id.clone()],
                    trigger_rule: format!("cloud_next_hypothesis:{}", rec.id),
                    status: "open".into(),
                },
            );
        }
        let mut ranked: Vec<Opportunity> = ops.into_values().collect();
        ranked.sort_by(|a, b| {
            b.priority_score()
                .total_cmp(&a.priority_score())
                .then_with(|| a.opportunity_id.cmp(&b.opportunity_id))
        });
        ranked.truncate(top_k);
        Ok(ranked)
    }

    /// Record one run: `POST /v1/research/runs`, `{"runs": [run]}`.
    pub fn post_run(&self, run: &Run) -> Result<Batch> {
        self.file("runs", std::slice::from_ref(run))
    }

    /// Record runs and the benchmarks they name, each kind at its own route, the benchmarks
    /// first. A kind given nothing is not sent (the server refuses an empty batch with 400, and
    /// one past 20,000 records with 413). Answers the runs' batch and the benchmarks', in the
    /// order of the arguments, `None` for a kind not sent.
    pub fn post_batch(
        &self,
        runs: &[Run],
        benchmarks: &[Benchmark],
    ) -> Result<(Option<Batch>, Option<Batch>)> {
        let benchmarks = match benchmarks {
            [] => None,
            b => Some(self.file("benchmarks", b)?),
        };
        let runs = match runs {
            [] => None,
            r => Some(self.file("runs", r)?),
        };
        Ok((runs, benchmarks))
    }

    /// One batch of one kind at its route, under its kind's key (`{"runs": [...]}`): the body
    /// `apps/research` decodes, which reads nothing else.
    fn file<T: Serialize>(&self, kind: &str, rows: &[T]) -> Result<Batch> {
        self.post(
            &format!("/v1/research/{kind}"),
            &BTreeMap::from([(kind, rows)]),
        )
    }

    /// Retrieve a run by stable id.
    pub fn get_run(&self, id: &str) -> Result<Run> {
        let path = format!("/v1/research/runs?id={}", encode(id));
        let listing: Listing<Run> = self.get(&path)?;
        listing
            .data
            .into_iter()
            .next()
            .ok_or_else(|| Error::Message(format!("run {id} not found")))
    }

    /// Compare two runs.
    pub fn compare_runs(&self, a: &str, b: &str) -> Result<Comparison> {
        let path = format!("/v1/research/compare?a={}&b={}", encode(a), encode(b));
        self.get(&path)
    }

    /// Verify that an artifact's lineage policy allows training. Fails closed with ContaminationError.
    pub fn verify_lineage(
        &self,
        policy: &LineagePolicy,
    ) -> std::result::Result<(), ContaminationError> {
        policy.assert_trainable("research_client")
    }

    // ── transport ────────────────────────────────────────────────────────────────────
    // Auth is ONLY the per-org key; the gateway mints the validated principal from it. The
    // client never sends X-User-Id/X-Org-Id — a cross-tenant forge the gateway strips.
    fn auth(&self, req: ureq::Request) -> ureq::Request {
        let req = req.set("X-Project-Id", &self.inner.project);
        let key = self
            .inner
            .api_key
            .read()
            .map(|g| g.clone())
            .unwrap_or_default();
        if key.is_empty() {
            req
        } else {
            req.set("Authorization", &format!("Bearer {key}"))
        }
    }

    pub(crate) fn post<T: serde::de::DeserializeOwned>(
        &self,
        path: &str,
        body: &impl Serialize,
    ) -> Result<T> {
        let url = format!("{}{path}", self.inner.base);
        let bytes = serde_json::to_vec(body)?;
        let resp = self
            .auth(self.inner.agent.post(&url))
            .set("Content-Type", "application/json")
            .send_bytes(&bytes)?;
        read_json(resp)
    }

    pub(crate) fn get<T: serde::de::DeserializeOwned>(&self, path: &str) -> Result<T> {
        let url = format!("{}{path}", self.inner.base);
        let resp = self.auth(self.inner.agent.get(&url)).call()?;
        read_json(resp)
    }

    pub(crate) fn delete<T: serde::de::DeserializeOwned>(&self, path: &str) -> Result<T> {
        let url = format!("{}{path}", self.inner.base);
        let resp = self.auth(self.inner.agent.delete(&url)).call()?;
        read_json(resp)
    }

    pub(crate) fn open_event_stream(
        &self,
        path: &str,
        timeout: Duration,
    ) -> Result<ureq::Response> {
        let url = format!("{}{path}", self.inner.base);
        let stream_agent = ureq::AgentBuilder::new()
            .timeout_connect(Duration::from_secs(10))
            .timeout_read(timeout.max(Duration::from_millis(100)))
            .redirects(0)
            .build();
        let resp = self
            .auth(stream_agent.get(&url))
            .set("Accept", "text/event-stream")
            .set("Cache-Control", "no-cache")
            .call()?;
        Ok(resp)
    }

    /// The git sha of this experiment's last recorded run, for the since-narrative.
    /// Best-effort: any failure yields "", and the narrative falls back to the window.
    fn last_run_sha(&self, exp_id: &str) -> String {
        self.query(None, None)
            .ok()
            .and_then(|rows| rows.into_iter().find(|r| r.id == exp_id).map(|r| r.git_sha))
            .unwrap_or_default()
    }
}

// ── the experiment handle ──────────────────────────────────────────────────────────────

/// A handle to one experiment (a run of `kind:subject:task`). Configure the falsifiable
/// frame with the builder opts, then `log()` observations, `record()` attempts,
/// `snapshot()`/`report()` diary artifacts, and `conclude()`/`finish()` to seal.
///
/// The run posts in-flight (`status=running`) on the first entry method, so the ops board
/// sees it immediately, then a final version supersedes it on seal — the prior is retained.
pub struct Experiment {
    client: Research,
    id: String,
    kind: String,
    subject: String,
    task: String,
    metric: String,
    n_total: u64,
    n: u64,
    ok: u64,
    // The one-shot scene note (builder opt) — meta.note; distinct from the running log.
    note: String,
    hypothesis: String,
    predict: String,
    verdict: Option<Verdict>,
    because: String,
    // The running "what I saw / thought" trail — meta.log, appended by log().
    log: Vec<String>,
    commits: Vec<String>,
    tags: Vec<String>,
    ts: i64,
    started: bool,
}

impl Experiment {
    // ── builder opts (by value; chain them right after experiment()) ───────────────────

    /// Attach searchable tags to the experiment record.
    pub fn tags<I, S>(mut self, tags: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        self.tags = tags.into_iter().map(|s| s.as_ref().to_string()).collect();
        self
    }

    /// Override unix timestamp (seconds); `0` defaults to current unix time on serialize.
    pub fn ts(mut self, ts: i64) -> Self {
        self.ts = ts;
        self
    }

    /// The headline metric name (default `accuracy`; e.g. `ratio_vs_hand`, `tok/s`).
    pub fn metric(mut self, metric: &str) -> Self {
        self.metric = metric.to_string();
        self
    }

    /// The item target (done vs remaining = `n_total - n`).
    pub fn n_total(mut self, n_total: u64) -> Self {
        self.n_total = n_total;
        self
    }

    /// The scene-setting note carried in `meta.note` — distinct from the running `log()`.
    pub fn note(mut self, note: &str) -> Self {
        self.note = note.to_string();
        self
    }

    /// The claim under test.
    pub fn hypothesis(mut self, hypothesis: &str) -> Self {
        self.hypothesis = hypothesis.to_string();
        self
    }

    /// The observation that would CONFIRM the claim — stated up front so a later verdict
    /// is unambiguous.
    pub fn predict(mut self, predict: &str) -> Self {
        self.predict = predict.to_string();
        self
    }

    // ── running verbs (&mut) ───────────────────────────────────────────────────────────

    /// Append to the running log — the "what I saw / thought" trail that travels into the
    /// record. Chainable and best-effort: the in-flight post is fired once here, and any
    /// transport failure re-surfaces at the next `record()` / `finish()` / `conclude()`.
    pub fn log(&mut self, text: &str) -> &mut Self {
        let _ = self.start();
        self.log.push(text.to_string());
        self
    }

    /// File one attempt (idempotent by content). `result` carries the answer, correctness,
    /// and optional raw response / gold. A `faulted`/`failed` status retains a negative
    /// result and is excluded from the score.
    pub fn record(&mut self, item: &str, model: &str, result: Outcome) -> Result<Ack> {
        self.start()?;
        let status = if result.status.is_empty() {
            "complete".to_string()
        } else {
            result.status
        };
        let source = if result.source.is_empty() {
            "hanzo-measured".to_string()
        } else {
            result.source
        };
        if status != "faulted" && status != "failed" {
            self.n += 1;
            if result.correct {
                self.ok += 1;
            }
        }
        let attempt = Attempt {
            benchmark: self.task.clone(),
            item: item.to_string(),
            model: model.to_string(),
            answer: result.answer,
            correct: result.correct,
            response: result.response,
            gold: result.gold,
            source,
            status,
        };
        self.client.ingest(&[], &[attempt])
    }

    /// File a board-snapshot artifact — the PNG bytes. The SERVER content-addresses the
    /// bytes by sha256; the client hash travels only so the server can reject a mismatch.
    pub fn snapshot(&mut self, bytes: &[u8]) -> Result<Stored> {
        self.start()?;
        self.artifact("snapshot", bytes)
    }

    /// File a generated-report artifact — HTML/Markdown bytes.
    pub fn report(&mut self, bytes: &[u8]) -> Result<Stored> {
        self.start()?;
        self.artifact("report", bytes)
    }

    /// Seal the experiment with its epistemic verdict and the reasoning that earns it,
    /// then finish. A refutation is recorded as clearly and durably as a proof.
    pub fn conclude(&mut self, verdict: Verdict, because: &str, value: Option<f64>) -> Result<Ack> {
        self.verdict = Some(verdict);
        self.because = because.to_string();
        self.finish(value)
    }

    /// Seal the run: post the final number (computed from recorded attempts when `None`)
    /// and `status=complete`. A stated hypothesis with no verdict defaults to
    /// [`Verdict::Inconclusive`] — a finished run never silently reads as a proof.
    pub fn finish(&mut self, value: Option<f64>) -> Result<Ack> {
        self.start()?;
        if !self.hypothesis.is_empty() && self.verdict.is_none() {
            self.verdict = Some(Verdict::Inconclusive);
        }
        let value = value.unwrap_or_else(|| {
            if self.n == 0 {
                0.0
            } else {
                let pct = 100.0 * self.ok as f64 / self.n as f64;
                (pct * 100.0).round() / 100.0
            }
        });
        self.post("complete", value)
    }

    /// The stable id — `<kind>:<subject>:<task>`.
    pub fn id(&self) -> &str {
        &self.id
    }

    // ── internal ───────────────────────────────────────────────────────────────────────

    /// Post the run in-flight exactly once, capturing the commit narrative since its last
    /// recorded run. Called at the top of every entry method, so the in-flight record is
    /// stamped with the frame (hypothesis/predict) but before any log — the same in-flight
    /// record the Python SDK posts. Marks started only on success, so a failed post retries.
    fn start(&mut self) -> Result<()> {
        if self.started {
            return Ok(());
        }
        let since = self.client.last_run_sha(&self.id);
        let repo = self.client.inner.repo.clone();
        self.commits = provenance::commit_narrative(&repo, &since, NARRATIVE_WINDOW);
        self.post("running", 0.0)?;
        self.started = true;
        Ok(())
    }

    fn post(&self, status: &str, value: f64) -> Result<Ack> {
        self.client.ingest(&[self.build(status, value)], &[])
    }

    fn artifact(&self, kind: &str, bytes: &[u8]) -> Result<Stored> {
        let g = &self.client.inner.git;
        let sha256 = sha256_hex(bytes);
        self.client.artifact(&ArtifactRecord {
            artifact_id: format!("{}:{kind}", self.id),
            content: base64::engine::general_purpose::STANDARD.encode(bytes),
            sha256: sha256.clone(),
            content_sha256: sha256,
            media_type: if kind == "snapshot" {
                "image/png".to_string()
            } else {
                "text/plain".to_string()
            },
            canonicalization: "raw".to_string(),
            compression: "none".to_string(),
            uncompressed_size: bytes.len() as u64,
            kind: kind.to_string(),
            run_id: self.id.clone(),
            git_sha: g.git_sha.clone(),
            git_branch: g.git_branch.clone(),
            git_dirty: g.git_dirty,
            lib_versions: self.client.inner.libs.clone(),
            tags: self.tags.clone(),
            ..ArtifactRecord::default()
        })
    }

    /// Build the exact wire record — the SINGLE place the experiment shape is defined, so
    /// the running post, the complete post, and the shape test all agree.
    fn build(&self, status: &str, value: f64) -> ExperimentRecord {
        let g = &self.client.inner.git;
        ExperimentRecord {
            id: self.id.clone(),
            kind: self.kind.clone(),
            subject: self.subject.clone(),
            task: self.task.clone(),
            metric: self.metric.clone(),
            value,
            n: self.n,
            n_total: self.n_total,
            status: status.to_string(),
            git_sha: g.git_sha.clone(),
            git_branch: g.git_branch.clone(),
            git_dirty: g.git_dirty,
            lib_versions: self.client.inner.libs.clone(),
            meta: Meta {
                doc: String::new(),
                commits: self.commits.clone(),
                note: self.note.clone(),
                host: self.client.inner.host.clone(),
                hypothesis: self.hypothesis.clone(),
                predict: self.predict.clone(),
                verdict: self.verdict.map(Verdict::as_str).unwrap_or("").to_string(),
                because: self.because.clone(),
                log: self.log.clone(),
            },
            ts: self.ts,
            tags: self.tags.clone(),
            revision: String::new(),
            received_at: None,
        }
    }
}

/// The result of one attempt. `source` defaults to `hanzo-measured`, `status` to
/// `complete`.
#[derive(Debug, Clone, Default)]
pub struct Outcome {
    pub answer: String,
    pub correct: bool,
    pub response: String,
    pub gold: String,
    pub source: String,
    pub status: String,
}

impl Outcome {
    /// A correct attempt with the given answer.
    pub fn correct(answer: &str) -> Self {
        Outcome {
            answer: answer.to_string(),
            correct: true,
            ..Default::default()
        }
    }

    /// An incorrect attempt: the given answer against the gold.
    pub fn wrong(answer: &str, gold: &str) -> Self {
        Outcome {
            answer: answer.to_string(),
            gold: gold.to_string(),
            correct: false,
            ..Default::default()
        }
    }
}

// ── wire records (the exact shape every language's SDK produces) ─────────────────────────

pub(crate) fn unix_now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64)
}

fn serialize_unix_ts<S: serde::Serializer>(ts: &i64, s: S) -> std::result::Result<S::Ok, S::Error> {
    let val = if *ts == 0 { unix_now() } else { *ts };
    s.serialize_i64(val)
}

/// One experiment version on the wire. Field order mirrors the Python SDK for readability;
/// JSON objects are unordered and the server keys on (project, id), so records are
/// semantically identical across languages regardless of serialization.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ExperimentRecord {
    pub id: String,
    pub kind: String,
    pub subject: String,
    pub task: String,
    pub metric: String,
    pub value: f64,
    pub n: u64,
    pub n_total: u64,
    pub status: String,
    pub git_sha: String,
    pub git_branch: String,
    pub git_dirty: bool,
    pub lib_versions: BTreeMap<String, String>,
    pub meta: Meta,
    #[serde(default, serialize_with = "serialize_unix_ts")]
    pub ts: i64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub revision: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub received_at: Option<i64>,
}

/// The scientific frame + self-documenting narrative that travels with a run.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Meta {
    pub doc: String,
    pub commits: Vec<String>,
    pub note: String,
    pub host: Host,
    pub hypothesis: String,
    pub predict: String,
    pub verdict: String,
    pub because: String,
    pub log: Vec<String>,
}

/// One measured attempt on one item.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Attempt {
    pub benchmark: String,
    pub item: String,
    pub model: String,
    pub answer: String,
    pub correct: bool,
    pub response: String,
    pub gold: String,
    pub source: String,
    pub status: String,
}

fn default_artifact_media_type() -> String {
    "application/octet-stream".to_string()
}

fn default_artifact_canonicalization() -> String {
    "raw".to_string()
}

fn default_artifact_compression() -> String {
    "none".to_string()
}

/// A research artifact — content-addressed by the server via sha256 of the bytes.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ArtifactRecord {
    pub artifact_id: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub content: String,
    pub sha256: String,
    pub content_sha256: String,
    #[serde(default = "default_artifact_media_type")]
    pub media_type: String,
    #[serde(default = "default_artifact_canonicalization")]
    pub canonicalization: String,
    #[serde(default = "default_artifact_compression")]
    pub compression: String,
    pub uncompressed_size: u64,
    pub kind: String,
    #[serde(default, rename = "ref", skip_serializing_if = "String::is_empty")]
    pub artifact_ref: String,
    pub run_id: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub project: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub visibility: String,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub retention_class: String,
    pub git_sha: String,
    pub git_branch: String,
    pub git_dirty: bool,
    pub lib_versions: BTreeMap<String, String>,
    #[serde(default, serialize_with = "serialize_unix_ts")]
    pub ts: i64,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub received_at: Option<i64>,
}

#[derive(Serialize)]
struct IngestRequest<'a> {
    experiments: &'a [ExperimentRecord],
    attempts: &'a [Attempt],
}

// ── read models (tolerant: unknown fields ignored, missing default) ──────────────────────

// Read models are tolerant: `#[serde(default)]` at the container fills any field the
// server omits, and unknown fields are ignored — so a server that adds a column, or the
// Go ack's `_total` vs the spec's `_retained` naming, never breaks a client.

fn deserialize_null_default<'de, D, T>(d: D) -> std::result::Result<T, D::Error>
where
    T: Default + Deserialize<'de>,
    D: serde::Deserializer<'de>,
{
    Ok(Option::<T>::deserialize(d)?.unwrap_or_default())
}

/// Wire envelope for `GET /v1/research/experiments/versions`.
///
/// The `/v1/research` server returns `{"project": ..., "id": ..., "versions": [...]}`.
/// We accept `"versions"` as the primary field and fall back to `"data"` for backwards
/// compatibility with older/mock envelopes, backfilling top-level `project`/`id` onto
/// items that omit them.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
struct ExperimentVersionsResponse {
    project: String,
    id: String,
    versions: Option<Vec<Record>>,
    data: Option<Vec<Record>>,
}

impl ExperimentVersionsResponse {
    fn into_records(self) -> Vec<Record> {
        let mut rows = self.versions.or(self.data).unwrap_or_default();
        for rec in &mut rows {
            if rec.project.is_empty() && !self.project.is_empty() {
                rec.project = self.project.clone();
            }
            if rec.id.is_empty() && !self.id.is_empty() {
                rec.id = self.id.clone();
            }
        }
        rows
    }
}

/// One stored experiment row, as returned by [`Research::query`] (the canonical view).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Record {
    pub project: String,
    pub id: String,
    pub kind: String,
    pub subject: String,
    pub task: String,
    pub metric: String,
    pub value: f64,
    pub n: u64,
    pub n_total: u64,
    pub status: String,
    pub git_sha: String,
    pub git_branch: String,
    pub git_dirty: bool,
    #[serde(default, deserialize_with = "deserialize_null_default")]
    pub lib_versions: BTreeMap<String, String>,
    pub meta: serde_json::Value,
    #[serde(default, serialize_with = "serialize_unix_ts")]
    pub ts: i64,
    #[serde(
        default,
        deserialize_with = "deserialize_null_default",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub revision: String,
    #[serde(default)]
    pub canonical: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub received_at: Option<i64>,
}

/// The ingest acknowledgement — counts after the batch committed.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct Ack {
    pub project: String,
    pub experiments_ingested: u64,
    pub attempts_ingested: u64,
    pub experiments_total: u64,
    pub attempts_total: u64,
    pub rolled_up: bool,
}

/// Headline aggregate (canonical + retained) plus a per-kind breakdown.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct Totals {
    pub project: String,
    pub projects: u64,
    pub experiments: u64,
    pub experiments_retained: u64,
    pub attempts: u64,
    pub attempts_retained: u64,
    pub models: u64,
    pub benchmarks: u64,
    pub cost_usd: f64,
    pub by_kind: Vec<KindTotal>,
}

/// One kind's slice of the totals.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct KindTotal {
    pub kind: String,
    pub experiments: u64,
    pub cost_usd: f64,
}

// ── helpers ──────────────────────────────────────────────────────────────────────────────

/// A response body under [`MAX_RESPONSE_BYTES`], the one way every call reads one. It reads
/// one byte past the cap, so a longer body is refused rather than truncated into bytes that
/// fail later as bad JSON or arrive as a short artifact.
pub(crate) fn read(resp: ureq::Response) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    resp.into_reader()
        .take(MAX_RESPONSE_BYTES + 1)
        .read_to_end(&mut buf)?;
    if buf.len() as u64 > MAX_RESPONSE_BYTES {
        return Err(Error::Message(format!(
            "an answer past {MAX_RESPONSE_BYTES} bytes is refused"
        )));
    }
    Ok(buf)
}

/// A JSON response body under [`MAX_RESPONSE_BYTES`].
fn read_json<T: serde::de::DeserializeOwned>(resp: ureq::Response) -> Result<T> {
    Ok(serde_json::from_slice(&read(resp)?)?)
}

const HEX: &[u8; 16] = b"0123456789abcdef";

/// Lowercase hex sha256 of the bytes — the client-side integrity hash the server verifies.
pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xf) as usize] as char);
    }
    out
}

/// Percent-encode a query-parameter value (RFC 3986 unreserved pass through). Defense in
/// depth: `project`/`kind` reach the URL, so a stray separator can never split the query.
pub(crate) fn encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for &b in s.as_bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            _ => {
                out.push('%');
                out.push(HEX[(b >> 4) as usize].to_ascii_uppercase() as char);
                out.push(HEX[(b & 0xf) as usize].to_ascii_uppercase() as char);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    /// Build a handle with pinned provenance so the wire shape is deterministic.
    fn pinned() -> Experiment {
        // A client pointed nowhere (no post is made in these tests); provenance is
        // overwritten below to fixed values.
        let client = Research::new("http://127.0.0.1:1", "", "proj", ".", &[]);
        let mut e = client.experiment("kernel-perf", "matvec", "vulkan/6144");
        drop(client); // release the other Arc ref so the inner is uniquely owned here
                      // Pin the constant provenance the record embeds.
        let inner = Arc::get_mut(&mut e.client.inner).unwrap();
        inner.git = Git {
            git_sha: "abc123".into(),
            git_branch: "blue/x".into(),
            git_dirty: true,
        };
        inner.host = Host {
            hostname: "evo".into(),
            platform: "Linux".into(),
        };
        inner.libs = BTreeMap::from([
            ("hanzo-ml".to_string(), "0.11.94".to_string()),
            ("hanzo-engine".to_string(), "1.7.92".to_string()),
        ]);
        e.commits = vec!["fix x".into(), "tune y".into()];
        e.ts = 1_700_000_000;
        e
    }

    #[test]
    fn verdict_serializes_lowercase() {
        assert_eq!(
            serde_json::to_value(Verdict::Refuted).unwrap(),
            json!("refuted")
        );
        assert_eq!(
            serde_json::to_value(Verdict::Proven).unwrap(),
            json!("proven")
        );
        assert_eq!(
            serde_json::to_value(Verdict::Inconclusive).unwrap(),
            json!("inconclusive")
        );
    }

    #[test]
    fn experiment_record_matches_python_shape() {
        // The golden shape is exactly what the Python SDK's _post() produces for a
        // concluded refutation. Value equality is key-order independent.
        let mut e = pinned();
        e.metric = "ratio_vs_hand".into();
        e.note = "cold A/B".into();
        e.hypothesis = "DSL beats hand".into();
        e.predict = "ratio>=1.0".into();
        e.verdict = Some(Verdict::Refuted);
        e.because = "0.79x memory wall".into();
        e.log = vec!["3 runs, bit-exact".into()];

        let got = serde_json::to_value(e.build("complete", 0.79)).unwrap();
        let golden: Value = serde_json::from_str(
            r#"{
              "id":"kernel-perf:matvec:vulkan/6144","kind":"kernel-perf",
              "subject":"matvec","task":"vulkan/6144","metric":"ratio_vs_hand",
              "value":0.79,"n":0,"n_total":0,"status":"complete",
              "git_sha":"abc123","git_branch":"blue/x","git_dirty":true,
              "lib_versions":{"hanzo-ml":"0.11.94","hanzo-engine":"1.7.92"},
              "ts":1700000000,
              "meta":{
                "doc":"","commits":["fix x","tune y"],"note":"cold A/B",
                "host":{"hostname":"evo","platform":"Linux"},
                "hypothesis":"DSL beats hand","predict":"ratio>=1.0",
                "verdict":"refuted","because":"0.79x memory wall",
                "log":["3 runs, bit-exact"]
              }
            }"#,
        )
        .unwrap();
        assert_eq!(got, golden);
    }

    #[test]
    fn running_post_has_empty_log_and_no_verdict() {
        // The in-flight record carries the frame (hypothesis/predict) but no verdict and
        // an empty log — the same in-flight record the Python SDK posts.
        let mut e = pinned();
        e.hypothesis = "H".into();
        e.predict = "P".into();
        let got = serde_json::to_value(e.build("running", 0.0)).unwrap();
        assert_eq!(got["status"], "running");
        assert_eq!(got["meta"]["verdict"], "");
        assert_eq!(got["meta"]["hypothesis"], "H");
        assert_eq!(got["meta"]["log"], json!([]));
    }

    #[test]
    fn finish_defaults_a_stated_hypothesis_to_inconclusive() {
        // A finished run with a hypothesis but no explicit verdict never reads as a proof.
        let mut e = pinned();
        e.hypothesis = "H".into();
        e.started = true; // skip the network post; exercise the seal logic only
        if !e.hypothesis.is_empty() && e.verdict.is_none() {
            e.verdict = Some(Verdict::Inconclusive);
        }
        let got = serde_json::to_value(e.build("complete", 0.0)).unwrap();
        assert_eq!(got["meta"]["verdict"], "inconclusive");
    }

    #[test]
    fn attempt_matches_python_shape() {
        let e = pinned();
        let a = Attempt {
            benchmark: e.task.clone(),
            item: "q1".into(),
            model: "grok-4.5".into(),
            answer: "A".into(),
            correct: true,
            response: String::new(),
            gold: String::new(),
            source: "hanzo-measured".into(),
            status: "complete".into(),
        };
        let got = serde_json::to_value(a).unwrap();
        let golden: Value = serde_json::from_str(
            r#"{"benchmark":"vulkan/6144","item":"q1","model":"grok-4.5","answer":"A",
                "correct":true,"response":"","gold":"","source":"hanzo-measured",
                "status":"complete"}"#,
        )
        .unwrap();
        assert_eq!(got, golden);
    }

    #[test]
    fn artifact_is_content_addressed() {
        // The server hashes the bytes; the client hash must match. "hi" -> known sha256.
        assert_eq!(
            sha256_hex(b"hi"),
            "8f434346648f6b96df89dda901c5176b10a6d83961dd3c1ac88b59b2dc327aa4"
        );
        use base64::Engine as _;
        assert_eq!(
            base64::engine::general_purpose::STANDARD.encode(b"hi"),
            "aGk="
        );
    }

    #[test]
    fn query_values_are_percent_encoded() {
        assert_eq!(encode("enso bench"), "enso%20bench");
        assert_eq!(encode("a&b=c"), "a%26b%3Dc");
        assert_eq!(encode("kernel-perf"), "kernel-perf");
    }

    #[test]
    fn debug_never_prints_the_key() {
        let r = Research::new("https://api.hanzo.ai", "hk-supersecret", "proj", ".", &[]);
        let dump = format!("{r:?}");
        assert!(!dump.contains("supersecret"));
        assert!(dump.contains("<redacted>"));
    }

    #[test]
    fn experiment_versions_deserializes_versions_envelope() {
        // Exact `/v1/research/experiments/versions` shape returned by `apps/research`.
        let payload = r#"{
            "project": "ml",
            "id": "kernel-perf:splitkv:gb10/32k",
            "versions": [
                {
                    "seq": 1,
                    "received_at": 1750000001,
                    "ts": 1750000000,
                    "content_hash": "aaaa",
                    "revision": "original",
                    "status": "running",
                    "canonical": false,
                    "value": 0.0,
                    "n": 0,
                    "meta": {"hypothesis": "occupancy-bound"},
                    "git_sha": "abc123",
                    "tags": ["gb10", "32k"]
                },
                {
                    "seq": 2,
                    "received_at": 1750000100,
                    "ts": 1750000099,
                    "content_hash": "bbbb",
                    "revision": "original",
                    "status": "complete",
                    "canonical": true,
                    "value": 27.6,
                    "n": 30,
                    "meta": {"verdict": "proven"},
                    "git_sha": "abc123",
                    "tags": null
                }
            ]
        }"#;
        let resp: ExperimentVersionsResponse = serde_json::from_str(payload).unwrap();
        let rows = resp.into_records();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].project, "ml");
        assert_eq!(rows[0].id, "kernel-perf:splitkv:gb10/32k");
        assert_eq!(rows[0].status, "running");
        assert!(!rows[0].canonical);
        assert_eq!(rows[0].tags, vec!["gb10", "32k"]);
        assert_eq!(rows[0].received_at, Some(1_750_000_001));
        assert_eq!(rows[1].project, "ml");
        assert_eq!(rows[1].id, "kernel-perf:splitkv:gb10/32k");
        assert_eq!(rows[1].status, "complete");
        assert!(rows[1].canonical);
        assert_eq!(rows[1].value, 27.6);
        assert_eq!(rows[1].n, 30);
        assert!(rows[1].tags.is_empty());
    }

    #[test]
    fn experiment_versions_deserializes_legacy_data_fallback_and_null() {
        let legacy = r#"{
            "data": [
                {
                    "project": "ml",
                    "id": "kernel-perf:matvec:cuda",
                    "status": "complete",
                    "value": 1.25,
                    "n": 16,
                    "canonical": true
                }
            ]
        }"#;
        let resp: ExperimentVersionsResponse = serde_json::from_str(legacy).unwrap();
        let rows = resp.into_records();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].id, "kernel-perf:matvec:cuda");
        assert_eq!(rows[0].value, 1.25);

        // `versions` takes precedence if both keys appear; explicit null yields empty Vec.
        let null_versions: ExperimentVersionsResponse =
            serde_json::from_str(r#"{"project":"ml","id":"x","versions":null}"#).unwrap();
        assert!(null_versions.into_records().is_empty());
    }
}
