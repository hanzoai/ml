use super::*;

static TEST_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn schedule_matches_the_dsl_source_of_truth() {
    for rows in [1, 64, 2048, 2049, 5120, 16383, 16384, 17408, 248_320] {
        assert_eq!(
            pq2_schedule(rows),
            hanzo_kernel::ternary::pq2_0_gguf_schedule(rows),
            "rows={rows}"
        );
    }
}

#[test]
fn artifacts_are_distinct_per_schedule_and_dtype() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut seen = std::collections::HashSet::new();
    for nsg in [2usize, 4] {
        set_pq2_nsg(Some(nsg));
        for nr0 in [2usize, 4, 8] {
            set_pq2_nr0(Some(nr0));
            for bf16 in [false, true] {
                let (a, got_nsg, got_nr0) = pq2_matvec_artifact(5000, bf16);
                assert_eq!((got_nsg, got_nr0), (nsg, nr0));
                assert!(a.contains(&format!("_nsg{nsg}_nr{nr0}_")), "{a}");
                assert!(a.ends_with(if bf16 { "_bf16" } else { "_f32" }), "{a}");
                assert!(seen.insert(a), "duplicate pipeline identity {a}");

                let (p, got_nsg_p, got_nr0_p) = ptq1_matvec_artifact(5000, bf16);
                assert_eq!((got_nsg_p, got_nr0_p), (nsg, nr0));
                assert!(seen.insert(p), "duplicate pipeline identity {p}");
            }
        }
    }
    for (m, n, want_bm) in [
        (16usize, 5120usize, 32usize),
        (64, 1024, 32),
        (64, 5120, 64),
    ] {
        for bf16 in [false, true] {
            let (a, bm) = pq2_matmul_artifact(m, n, bf16);
            assert_eq!(bm, want_bm);
            seen.insert(a);
            let (p, bm_p) = ptq1_matmul_artifact(m, n, bf16);
            assert_eq!(bm_p, want_bm);
            seen.insert(p);
        }
    }
    assert_eq!(seen.len(), 24 + 8);
    set_pq2_nsg(None);
    set_pq2_nr0(None);
}

#[test]
fn eligibility() {
    assert_eq!(
        pq2_dsl_eligible(5120, 5120, 5120 * 40 * 34),
        Ok(5120 * 40 * 34 / 4)
    );
    assert!(pq2_dsl_eligible(3, 128, 3 * 34).is_err()); // odd block count
    assert!(pq2_dsl_eligible(4, 256, 10).is_err()); // short buffer
    assert!(pq2_dsl_eligible(4, 100, 1 << 20).is_err());
    assert_eq!(
        ptq1_dsl_eligible(3, 128, 3 * 28),
        Ok(3 * 7) // 28 B = 7 u32 words, even for odd block counts
    );
    assert!(ptq1_dsl_eligible(4, 256, 10).is_err());
}

#[test]
fn phase_and_backend_selection_policy_and_overrides() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    clear_op_overrides();
    set_dsl_policy_auto(false);

    // 1. Conservative default when policy auto is off and no overrides are set:
    //    FWHT=Dsl; PQ2/PTQ1/GDN/Flash=Legacy.
    assert_eq!(
        select_impl(QkBackend::Metal, QkOp::Fwht { block_size: 1024 }),
        QkImpl::Dsl
    );
    assert_eq!(
        select_impl(
            QkBackend::Metal,
            QkOp::Pq2 {
                m: 1,
                n: 5120,
                k: 5120
            }
        ),
        QkImpl::Legacy
    );
    assert_eq!(
        select_impl(
            QkBackend::Metal,
            QkOp::Ptq1 {
                m: 64,
                n: 5120,
                k: 5120
            }
        ),
        QkImpl::Legacy
    );

    // 2. Qualified hardware/phase policy (`ML_DSL_POLICY=auto` / `set_dsl_policy_auto(true)`):
    //    - Metal: FWHT=Dsl, PQ2 decode & prefill=Dsl, PTQ1 decode=Legacy / prefill=Dsl,
    //             GDN=Dsl, FlashAttn=Legacy.
    //    - CUDA/ROCm/Vulkan: FWHT=Dsl, PQ2/PTQ1/GDN/FlashAttn=Legacy unless overridden.
    set_dsl_policy_auto(true);
    assert_eq!(
        select_impl(
            QkBackend::Metal,
            QkOp::Pq2 {
                m: 1,
                n: 5120,
                k: 5120
            }
        ),
        QkImpl::Dsl
    );
    assert_eq!(
        select_impl(
            QkBackend::Metal,
            QkOp::Pq2 {
                m: 128,
                n: 5120,
                k: 5120
            }
        ),
        QkImpl::Dsl
    );
    assert_eq!(
        select_impl(
            QkBackend::Metal,
            QkOp::Ptq1 {
                m: 1,
                n: 5120,
                k: 5120
            }
        ),
        QkImpl::Legacy,
        "PTQ1 decode GEMV (m=1) must stay on Legacy on Metal under qualified policy"
    );
    assert_eq!(
        select_impl(
            QkBackend::Metal,
            QkOp::Ptq1 {
                m: 512,
                n: 5120,
                k: 5120
            }
        ),
        QkImpl::Dsl,
        "PTQ1 prefill GEMM (m>1) must select Dsl on Metal under qualified policy"
    );
    assert_eq!(
        select_impl(
            QkBackend::Metal,
            QkOp::Gdn {
                seq_len: 1,
                k_dim: 128,
                v_dim: 128
            }
        ),
        QkImpl::Dsl
    );
    assert_eq!(
        select_impl(
            QkBackend::Metal,
            QkOp::FlashAttn {
                batch: 1,
                n_heads: 24,
                seq_q: 1,
                seq_k: 64,
                head_dim: 256,
            }
        ),
        QkImpl::Dsl,
        "Short-context single-request Metal decode (seq_k<=128) must select single-pass warp-register DSL"
    );
    assert_eq!(
        select_impl(
            QkBackend::Metal,
            QkOp::FlashAttn {
                batch: 1,
                n_heads: 24,
                seq_q: 1,
                seq_k: 4096,
                head_dim: 256,
            }
        ),
        QkImpl::Legacy,
        "4K Metal decode must retain Legacy under qualified policy until Split-KV partition tuning surpasses Legacy"
    );
    assert_eq!(
        select_impl(
            QkBackend::Metal,
            QkOp::FlashAttn {
                batch: 4,
                n_heads: 24,
                seq_q: 1,
                seq_k: 64,
                head_dim: 256,
            }
        ),
        QkImpl::Legacy
    );
    for b in [QkBackend::Cuda, QkBackend::Rocm] {
        assert_eq!(select_impl(b, QkOp::Fwht { block_size: 1024 }), QkImpl::Dsl);
        assert_eq!(
            select_impl(
                b,
                QkOp::Pq2 {
                    m: 1,
                    n: 5120,
                    k: 5120
                }
            ),
            QkImpl::Legacy
        );
        assert_eq!(
            select_impl(
                b,
                QkOp::Ptq1 {
                    m: 512,
                    n: 5120,
                    k: 5120
                }
            ),
            QkImpl::Legacy
        );
        assert_eq!(
            select_impl(
                b,
                QkOp::Gdn {
                    seq_len: 1,
                    k_dim: 128,
                    v_dim: 128
                }
            ),
            QkImpl::Legacy
        );
        // Split-KV FlashAttention decode (seq_q <= 4) is promoted on CUDA & ROCm; prefill stays Legacy.
        assert_eq!(
            select_impl(
                b,
                QkOp::FlashAttn {
                    batch: 1,
                    n_heads: 24,
                    seq_q: 1,
                    seq_k: 4096,
                    head_dim: 256,
                }
            ),
            QkImpl::Dsl
        );
        assert_eq!(
            select_impl(
                b,
                QkOp::FlashAttn {
                    batch: 1,
                    n_heads: 24,
                    seq_q: 32,
                    seq_k: 4096,
                    head_dim: 256,
                }
            ),
            QkImpl::Legacy
        );
    }
    // ROCm small-batch/short-prefill ternary (2 <= m <= 64) selects Dsl; CUDA keeps Legacy (Blackwell FP4 MMA).
    assert_eq!(
        select_impl(
            QkBackend::Rocm,
            QkOp::Pq2 {
                m: 32,
                n: 5120,
                k: 5120
            }
        ),
        QkImpl::Dsl
    );
    assert_eq!(
        select_impl(
            QkBackend::Rocm,
            QkOp::Ptq1 {
                m: 32,
                n: 5120,
                k: 5120
            }
        ),
        QkImpl::Dsl
    );
    assert_eq!(
        select_impl(
            QkBackend::Cuda,
            QkOp::Pq2 {
                m: 32,
                n: 5120,
                k: 5120
            }
        ),
        QkImpl::Legacy
    );
    assert_eq!(
        select_impl(
            QkBackend::Cuda,
            QkOp::Ptq1 {
                m: 32,
                n: 5120,
                k: 5120
            }
        ),
        QkImpl::Legacy
    );

    // Vulkan Gate 3 promoted operators: FWHT, PQ2, PTQ1, GDN, and FlashAttn all select Dsl.
    assert_eq!(
        select_impl(QkBackend::Vulkan, QkOp::Fwht { block_size: 1024 }),
        QkImpl::Dsl
    );
    assert_eq!(
        select_impl(
            QkBackend::Vulkan,
            QkOp::Pq2 {
                m: 1,
                n: 5120,
                k: 5120
            }
        ),
        QkImpl::Dsl
    );
    assert_eq!(
        select_impl(
            QkBackend::Vulkan,
            QkOp::Ptq1 {
                m: 1,
                n: 5120,
                k: 5120
            }
        ),
        QkImpl::Dsl
    );
    assert_eq!(
        select_impl(
            QkBackend::Vulkan,
            QkOp::Gdn {
                seq_len: 1,
                k_dim: 128,
                v_dim: 128
            }
        ),
        QkImpl::Dsl
    );
    assert_eq!(
        select_impl(
            QkBackend::Vulkan,
            QkOp::FlashAttn {
                batch: 1,
                n_heads: 24,
                seq_q: 1,
                seq_k: 4096,
                head_dim: 256,
            }
        ),
        QkImpl::Dsl
    );

    // 3. Phase-specific overrides & emergency rollback take precedence over operation-level overrides and auto policy:
    set_ptq1_impl(QkImpl::Legacy);
    set_ptq1_prefill_impl(Some(QkImpl::Dsl));
    assert_eq!(
        select_impl(
            QkBackend::Cuda,
            QkOp::Ptq1 {
                m: 1,
                n: 5120,
                k: 5120
            }
        ),
        QkImpl::Legacy
    );
    assert_eq!(
        select_impl(
            QkBackend::Cuda,
            QkOp::Ptq1 {
                m: 64,
                n: 5120,
                k: 5120
            }
        ),
        QkImpl::Dsl
    );
    set_flash_decode_impl(Some(QkImpl::Legacy));
    assert_eq!(
        select_impl(
            QkBackend::Metal,
            QkOp::FlashAttn {
                batch: 1,
                n_heads: 24,
                seq_q: 1,
                seq_k: 64,
                head_dim: 256,
            }
        ),
        QkImpl::Legacy,
        "Explicit phase-specific rollback must override auto policy"
    );
    set_flash_decode_impl(Some(QkImpl::Dsl));
    assert_eq!(
        select_impl(
            QkBackend::Metal,
            QkOp::FlashAttn {
                batch: 1,
                n_heads: 24,
                seq_q: 1,
                seq_k: 32768,
                head_dim: 256,
            }
        ),
        QkImpl::Dsl
    );

    clear_op_overrides();
    reset_all_env_caches();
}

fn reset_all_env_caches() {
    for a in [
        &PQ2_IMPL,
        &PTQ1_IMPL,
        &GDN_IMPL,
        &FLASH_IMPL,
        &FWHT_IMPL,
        &PQ2_DECODE_IMPL,
        &PQ2_PREFILL_IMPL,
        &PTQ1_DECODE_IMPL,
        &PTQ1_PREFILL_IMPL,
        &GDN_DECODE_IMPL,
        &GDN_PREFILL_IMPL,
        &FLASH_DECODE_IMPL,
        &FLASH_PREFILL_IMPL,
        &DSL_POLICY_AUTO,
        &NR0_FORCE,
        &NSG_FORCE,
    ] {
        a.store(UNSET, Ordering::Relaxed);
    }
}

#[test]
fn ml_env_vars_precedence_and_legacy_fallback() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let vars = [
        "ML_PQ2_IMPL",
        "HANZO_PQ2_IMPL",
        "ML_PQ2_DECODE_IMPL",
        "HANZO_PQ2_DECODE_IMPL",
        "ML_PTQ1_PREFILL_IMPL",
        "HANZO_PTQ1_PREFILL_IMPL",
        "ML_GDN_IMPL",
        "HANZO_GDN_IMPL",
        "ML_FLASH_IMPL",
        "HANZO_FLASH_IMPL",
        "ML_FWHT_IMPL",
        "HANZO_FWHT_IMPL",
        "ML_DSL_POLICY",
        "HANZO_DSL_POLICY",
        "ML_PQ2_NR0",
        "HANZO_PQ2_NR0",
        "ML_PQ2_NSG",
        "HANZO_PQ2_NSG",
    ];
    for v in vars {
        unsafe { std::env::remove_var(v) };
    }
    reset_all_env_caches();

    // Legacy HANZO_* still works when ML_* is unset.
    unsafe {
        std::env::set_var("HANZO_PQ2_IMPL", "dsl");
        std::env::set_var("HANZO_FWHT_IMPL", "legacy");
        std::env::set_var("HANZO_PQ2_NR0", "8");
    }
    reset_all_env_caches();
    assert_eq!(pq2_impl(), QkImpl::Dsl);
    assert_eq!(fwht_impl(), QkImpl::Legacy);
    assert_eq!(pq2_matvec_artifact(5120, false).2, 8);

    // Canonical ML_* strictly wins over legacy HANZO_* when both are set.
    unsafe {
        std::env::set_var("ML_PQ2_IMPL", "legacy");
        std::env::set_var("ML_FWHT_IMPL", "dsl");
        std::env::set_var("ML_PQ2_NR0", "2");
        std::env::set_var("HANZO_PQ2_DECODE_IMPL", "legacy");
        std::env::set_var("ML_PQ2_DECODE_IMPL", "dsl");
        std::env::set_var("HANZO_DSL_POLICY", "off");
        std::env::set_var("ML_DSL_POLICY", "auto");
    }
    reset_all_env_caches();
    assert_eq!(pq2_impl(), QkImpl::Legacy);
    assert_eq!(fwht_impl(), QkImpl::Dsl);
    assert_eq!(pq2_matvec_artifact(5120, false).2, 2);
    assert_eq!(
        select_impl(
            QkBackend::Cuda,
            QkOp::Pq2 {
                m: 1,
                n: 5120,
                k: 5120
            }
        ),
        QkImpl::Dsl
    );
    assert_eq!(
        select_impl(
            QkBackend::Metal,
            QkOp::Ptq1 {
                m: 64,
                n: 5120,
                k: 5120
            }
        ),
        QkImpl::Dsl
    );

    for v in vars {
        unsafe { std::env::remove_var(v) };
    }
    reset_all_env_caches();
    assert!(dsl_policy_auto_enabled());
    assert_eq!(
        select_impl(
            QkBackend::Vulkan,
            QkOp::Pq2 {
                m: 1,
                n: 5120,
                k: 5120
            }
        ),
        QkImpl::Dsl
    );
    assert_eq!(
        select_impl(
            QkBackend::Cuda,
            QkOp::Pq2 {
                m: 1,
                n: 5120,
                k: 5120
            }
        ),
        QkImpl::Legacy
    );
    unsafe { std::env::set_var("ML_DSL_POLICY", "legacy") };
    reset_all_env_caches();
    assert!(!dsl_policy_auto_enabled());
    assert_eq!(
        select_impl(
            QkBackend::Vulkan,
            QkOp::Pq2 {
                m: 1,
                n: 5120,
                k: 5120
            }
        ),
        QkImpl::Legacy
    );
    unsafe { std::env::remove_var("ML_DSL_POLICY") };
    reset_all_env_caches();
}
