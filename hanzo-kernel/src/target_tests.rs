use super::*;
    use cubecl::cpu::CpuRuntime;

    #[test]
    fn all_portable_gpu_profiles_enforce_32k_shared_mem_ceiling() {
        let profiles = [
            TargetProfile::vulkan_spirv(),
            TargetProfile::vulkan_radv(),
            TargetProfile::vulkan_intel_arc(),
            TargetProfile::vulkan_console_ps5(),
            TargetProfile::wgpu_dx12_xbox(),
            TargetProfile::wgpu_dx12_desktop(),
            TargetProfile::wgpu_webgpu(),
            TargetProfile::wgpu_webgpu_min_spec(),
            TargetProfile::metal_apple_silicon(),
        ];
        for p in &profiles {
            assert!(
                p.memory.safe_shared_memory_bytes <= CONSERVATIVE_SHARED_MEM_BYTES,
                "{:?} violated 32 KiB guard: {}",
                p.device_class,
                p.memory.safe_shared_memory_bytes
            );
            // sdpa_blk with nt=256 uses 35,840 B > 32,768 B and MUST be rejected cleanly.
            let bad = LaunchSpec::new_1d("sdpa_blk", 256, sdpa_blk_shared_bytes(256));
            let err = p.validate_launch(&bad).expect_err("nt=256 must be rejected on <=32 KiB target");
            assert!(matches!(err, LaunchValidationError::SharedMemoryExceeded { .. }));

            // Recommended nt clamps cleanly to <= 128 (<= 17,920 B) and validates OK.
            let safe_nt = p.recommended_sdpa_blk_nt(256);
            assert!(safe_nt <= 128, "got safe_nt={safe_nt} on {:?}", p.device_class);
            let good = LaunchSpec::new_1d("sdpa_blk", safe_nt as u32, sdpa_blk_shared_bytes(safe_nt));
            p.validate_launch(&good).expect("recommended sdpa_blk nt must validate");
        }
    }

    #[test]
    fn cuda_and_rocm_allow_48k_schedules_and_gfx1151_sets_reuse() {
        let cuda = TargetProfile::cuda();
        assert!(cuda.caps.tensor_core_f16 && cuda.caps.tensor_core_i8 && cuda.caps.async_copy);
        let spec_256 = LaunchSpec::new_1d("sdpa_blk", 256, sdpa_blk_shared_bytes(256));
        cuda.validate_launch(&spec_256).expect("CUDA allows 35 KiB sdpa_blk");

        let gfx = TargetProfile::rocm_gfx1151();
        assert_eq!(gfx.api, BackendApi::RocmHip);
        assert!(gfx.memory.unified_memory && gfx.memory.prefer_buffer_reuse);
        gfx.validate_launch(&spec_256).expect("GFX1151 ROCm allows 35 KiB sdpa_blk");

        let cdna = TargetProfile::rocm_cdna();
        assert_eq!(cdna.subgroup.preferred_width, 64);
        assert!(cdna.subgroup.supports_wave64);
    }

    #[test]
    fn metal_rejects_int8_tensor_core_and_tunes_tg128() {
        let metal = TargetProfile::metal_apple_silicon();
        assert!(metal.caps.tensor_core_f16);
        assert!(!metal.caps.tensor_core_i8);
        assert!(!metal.caps.dp4a_i8);
        assert!(metal.caps.tg128_tuning);
        assert_eq!(metal.recommended_norm_nt(256), 128);
        assert_eq!(metal.recommended_rope_block(), 128);

        let mut i8_tc = LaunchSpec::new_1d("mma_hello_i8", 32, 1024);
        i8_tc.requires_tensor_core_i8 = true;
        let err = metal.validate_launch(&i8_tc).unwrap_err();
        assert!(matches!(
            err,
            LaunchValidationError::UnsupportedCapability {
                capability: "tensor_core_i8",
                ..
            }
        ));
    }

    #[test]
    fn adapter_descriptor_matrix_parity_and_mmq_tile_clamping() {
        let ps5 = TargetProfile::from_adapter_descriptor(
            "AMD Radeon Console Oberon",
            "vulkan",
            65536,
            1024,
            32,
            64,
            true,
            false,
            false,
            true,
        );
        assert_eq!(ps5.device_class, DeviceClass::AmdConsoleRdna2);
        assert_eq!(ps5.memory.safe_shared_memory_bytes, CONSERVATIVE_SHARED_MEM_BYTES);
        assert!(!ps5.caps.dp4a_i8);

        let arc = TargetProfile::from_adapter_descriptor(
            "Intel(R) Arc(TM) A770 Graphics",
            "vulkan",
            32768,
            1024,
            16,
            32,
            true,
            true,
            true,
            false,
        );
        assert_eq!(arc.device_class, DeviceClass::IntelArcXe);
        assert!(arc.caps.dp4a_i8 && arc.caps.coopmat_spirv);
        assert_eq!(arc.mmq_lds_budget(), CONSERVATIVE_SHARED_MEM_BYTES);

        let xbox = TargetProfile::from_adapter_descriptor(
            "Microsoft Xbox RDNA2",
            "dx12",
            32768,
            256,
            32,
            64,
            true,
            false,
            false,
            true,
        );
        assert_eq!(xbox.api, BackendApi::WgpuDx12);
        assert_eq!(xbox.device_class, DeviceClass::AmdConsoleRdna2);
        assert!(xbox.caps.shader_f16);
        assert!(!xbox.caps.tensor_core_f16);

        // BM=64, BN=128 WMMA MMQ tile consumes 38,912 B > 32 KiB: must downsize cleanly.
        assert!(mmq_wmma_shared_bytes(64, 128) > CONSERVATIVE_SHARED_MEM_BYTES);
        let (wm, wn, rm, rn) = xbox.recommended_mmq_tile(2, 4, 2, 2, false);
        let bm = wm * rm * 16;
        let bn = wn * rn * 16;
        assert!(mmq_wmma_shared_bytes(bm, bn) <= CONSERVATIVE_SHARED_MEM_BYTES);
        assert!(wm * wn * (xbox.subgroup.preferred_width as usize) <= 256);
    }

    #[test]
    fn cpu_host_profile_and_runtime_probing_work() {
        let cpu_prof = TargetProfile::cpu_host();
        assert_eq!(cpu_prof.target, Target::Cpu);
        assert!(cpu_prof.recommended_norm_nt(256) >= 64);

        let client = CpuRuntime::client(&Default::default());
        let probed = TargetProfile::from_runtime(&client);
        assert_eq!(probed.target, Target::Cpu);
        let norm_spec = LaunchSpec::new_1d("rms_norm_blk", 64, norm_blk_shared_bytes(64));
        probed.validate_launch(&norm_spec).expect("CPU host norm validates");
    }

    #[test]
    fn cross_module_launch_validators_enforce_target_ceilings() {
        let ps5 = TargetProfile::vulkan_console_ps5();
        let xbox = TargetProfile::wgpu_dx12_xbox();
        let arc = TargetProfile::vulkan_intel_arc();
        let metal = TargetProfile::metal_apple_silicon();
        let cuda = TargetProfile::cuda();
        let gfx1151 = TargetProfile::rocm_gfx1151();

        for p in [&ps5, &xbox, &arc, &metal] {
            // sdpa_blk: 256 fails 32 KiB guard; recommended nt (128) passes.
            assert!(crate::attn::sdpa_blk_validate(p, 256).is_err());
            let safe_nt = p.recommended_sdpa_blk_nt(256);
            assert!(crate::attn::sdpa_blk_validate(p, safe_nt).is_ok());

            // mmq: 64x128 tile blows 32 KiB; downsized tile passes.
            assert!(crate::mmq::mmq_validate_tile(p, "mmq_q4k_wmma_tile", 2, 4, 2, 2, 32, false).is_err());
            let (wm, wn, rm, rn) = p.recommended_mmq_tile(2, 4, 2, 2, false);
            assert!(crate::mmq::mmq_validate_tile(p, "mmq_q4k_wmma_tile", wm, wn, rm, rn, 32, false).is_ok());

            // norm & rope: recommended block validates.
            let n_nt = p.recommended_norm_nt(128);
            assert!(crate::norm::norm_blk_validate(p, "rms_norm_blk", n_nt).is_ok());
            assert!(crate::rope::rope_validate(p, false, p.recommended_rope_block()).is_ok());
        }

        // Fixed 32x64 MMQ with wave64 (8 * 64 = 512) must fail on 256-thread Xbox/WebGPU, pass on PS5/GFX1151.
        assert!(crate::mmq::mmq_validate_fixed(&xbox, "mmq_q4k_wmma_blk", 64).is_err());
        assert!(crate::mmq::mmq_validate_fixed(&xbox, "mmq_q4k_wmma_blk", 32).is_ok());
        assert!(crate::mmq::mmq_validate_fixed(&ps5, "mmq_q4k_wmma_blk", 64).is_ok());
        assert!(crate::mmq::mmq_validate_fixed(&gfx1151, "mmq_q4k_wmma_blk", 64).is_ok());

        // GDN lanes: wave64/32 vs CPU scalar, and flash_attn_shared_bytes d=128 vs d=256.
        assert!(crate::gdn::gdn_validate(&ps5, 64, 32).is_ok());
        assert!(crate::gdn::gdn_validate(&cuda, 64, 64).is_err());
        assert!(flash_attn_shared_bytes(16, 16, 128) <= CONSERVATIVE_SHARED_MEM_BYTES);
        assert!(flash_attn_shared_bytes(16, 16, 256) > CONSERVATIVE_SHARED_MEM_BYTES);
    }
