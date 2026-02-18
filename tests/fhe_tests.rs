//! FHE-encrypted operation tests.
//!
//! These tests are slow (minutes per test) due to FHE key generation and homomorphic
//! computation. They verify that the encrypted operations produce the same results as
//! their plaintext counterparts, and print performance statistics.

use rand::Rng;
use tfhe::integer::RadixClientKey;
use tfhe::integer::U256;

#[cfg(not(feature = "gpu"))]
use tfhe::integer::gen_keys_radix;
#[cfg(not(feature = "gpu"))]
use tfhe::shortint::parameters::PARAM_MESSAGE_2_CARRY_2_KS_PBS;

use tfhe_ecdsa_rs::constants::*;
use tfhe_ecdsa_rs::fhe_ops;
use tfhe_ecdsa_rs::plaintext;
use tfhe_ecdsa_rs::stats::Stats;
use tfhe_ecdsa_rs::types::{EncUint256, FheContext, FheContextConfig, InternalServerKey};

use crate::common::*;

use k256::elliptic_curve::ops::MulByGenerator;
use k256::elliptic_curve::sec1::ToEncodedPoint;
use k256::elliptic_curve::PrimeField;
use k256::{ProjectivePoint, Scalar};

mod common;

fn u64_to_u256(val: u64) -> U256 {
    U256::from(val)
}

#[cfg(not(feature = "gpu"))]
fn gen_test_keys() -> (RadixClientKey, InternalServerKey) {
    let (client_key, raw_server_key) =
        gen_keys_radix(PARAM_MESSAGE_2_CARRY_2_KS_PBS, NUM_BLOCKS_64);
    (client_key, InternalServerKey::Cpu(raw_server_key))
}

#[cfg(feature = "gpu")]
fn gen_test_keys() -> (RadixClientKey, InternalServerKey) {
    use tfhe::core_crypto::gpu::vec::GpuIndex;
    use tfhe::core_crypto::gpu::CudaStreams;
    use tfhe::integer::gpu::gen_keys_radix_gpu;
    use tfhe::shortint::parameters::PARAM_GPU_MULTI_BIT_GROUP_4_MESSAGE_2_CARRY_2_KS_PBS;

    let gpu_index = 0;
    let streams = CudaStreams::new_single_gpu(GpuIndex::new(gpu_index));
    let (client_key, cuda_key) = gen_keys_radix_gpu(
        PARAM_GPU_MULTI_BIT_GROUP_4_MESSAGE_2_CARRY_2_KS_PBS,
        NUM_BLOCKS_64,
        &streams,
    );
    (client_key, InternalServerKey::new_cuda(cuda_key, streams))
}

#[cfg(feature = "gpu")]
fn gen_multi_gpu_contexts(
    num_contexts: usize,
    build_precomputed_table: bool,
    max_precomputed_windows: Option<usize>,
    scalar_window_bits: usize,
) -> Option<(RadixClientKey, Vec<FheContext>)> {
    use tfhe::core_crypto::gpu::get_number_of_gpus;
    use tfhe::core_crypto::gpu::vec::GpuIndex;
    use tfhe::core_crypto::gpu::CudaStreams;
    use tfhe::integer::gpu::gen_keys_radix_gpu;
    use tfhe::shortint::parameters::PARAM_GPU_MULTI_BIT_GROUP_4_MESSAGE_2_CARRY_2_KS_PBS;

    let gpu_count = get_number_of_gpus() as usize;
    if gpu_count < num_contexts {
        return None;
    }

    let bootstrap_stream = CudaStreams::new_single_gpu(GpuIndex::new(0));
    let (client_key, _unused_key) = gen_keys_radix_gpu(
        PARAM_GPU_MULTI_BIT_GROUP_4_MESSAGE_2_CARRY_2_KS_PBS,
        NUM_BLOCKS_64,
        &bootstrap_stream,
    );

    let gpu_indexes: Vec<u32> = (0..num_contexts as u32).collect();
    let contexts = FheContext::multi_gpu_contexts(
        &client_key,
        &gpu_indexes,
        FheContextConfig {
            build_precomputed_table,
            max_precomputed_windows,
            scalar_window_bits,
        },
    );
    Some((client_key, contexts))
}

fn random_scalar_for_windows(num_windows: usize, window_bits: usize) -> (U256, Scalar) {
    let num_bits = num_windows * window_bits;
    assert!(num_bits > 0 && num_bits <= 256);

    let mut rng = rand::thread_rng();
    let mut k_u256;
    let mut k_scalar;

    loop {
        let mut words = [0u64; 4];
        for w in words.iter_mut() {
            *w = rng.gen();
        }
        k_u256 = U256::from(words);

        if num_bits < 256 {
            let mask = (U256::ONE << num_bits as u32) - U256::ONE;
            k_u256 &= mask;
        }

        // Convert to k256::Scalar via big-endian bytes
        let mut be_bytes = [0u8; 32];
        k_u256.copy_to_le_byte_slice(&mut be_bytes);
        be_bytes.reverse();

        if let Some(s) = Scalar::from_repr(be_bytes.into()).into() {
            k_scalar = s;
            if k_u256 > U256::ZERO {
                break;
            }
        }
    }

    (k_u256, k_scalar)
}

fn scalar_to_expected_affine(k_scalar: &Scalar) -> (U256, U256) {
    let expected_point = ProjectivePoint::mul_by_generator(&k_scalar).to_affine();
    let encoded = expected_point.to_encoded_point(false);
    let bytes = encoded.as_bytes();

    let mut x_be = [0u8; 32];
    let mut y_be = [0u8; 32];
    x_be.copy_from_slice(&bytes[1..33]);
    y_be.copy_from_slice(&bytes[33..65]);

    let expected_x = plaintext::int_to_u256(&x_be);
    let expected_y = plaintext::int_to_u256(&y_be);
    (expected_x, expected_y)
}

#[cfg(feature = "gpu")]
fn run_scalar_mul_test_multi_gpu(num_windows: usize, window_bits: usize) {
    use tfhe::core_crypto::gpu::get_number_of_gpus;
    plaintext::ensure_supported_scalar_window_bits(window_bits);

    let gpu_count = get_number_of_gpus() as usize;
    if gpu_count == 0 {
        println!("Skipping scalar multi-GPU test: no GPU detected");
        return;
    }
    let global_stats = Stats::default();

    let _timer = global_stats.time_scope("init_ctx");
    let worker_count = gpu_count.min(num_windows.max(1));
    let Some((client_key, contexts)) =
        gen_multi_gpu_contexts(worker_count, true, Some(num_windows), window_bits)
    else {
        println!("Skipping scalar multi-GPU test: unable to initialize GPU contexts");
        return;
    };
    drop(_timer);

    println!(
        "Running scalar multi-GPU test with {} windows ({} bits/window, {} total bits) on {} GPU(s)",
        num_windows,
        window_bits,
        num_windows * window_bits,
        contexts.len()
    );

    let input_ctx = &contexts[0];
    let num_bits = num_windows * window_bits;
    let (k_u256, k_scalar) = random_scalar_for_windows(num_windows, window_bits);
    let (expected_x, expected_y) = scalar_to_expected_affine(&k_scalar);
    println!("Scalar (U256): {:?}", k_u256);

    let mut k_bits = Vec::with_capacity(num_bits);
    for i in 0..num_bits {
        let bit_val = ((k_u256 >> i as u32) & U256::ONE) == U256::ONE;
        k_bits.push(input_ctx.encrypt_bool(bit_val, &client_key));
    }

    let _timer = global_stats.time_scope("global_stats");

    let res_point = fhe_ops::scalar_multiplication_multi_gpu(&k_bits, &contexts);

    let x = res_point.x.decrypt_using_context(&client_key, input_ctx);
    let y = res_point.y.decrypt_using_context(&client_key, input_ctx);
    let z = res_point.z.decrypt_using_context(&client_key, input_ctx);

    drop(_timer);

    if z == U256::ZERO {
        assert!(
            bool::from(k_scalar.is_zero()),
            "FHE result is Identity but scalar was non-zero"
        );
    } else {
        let (x_aff, y_aff) = plaintext::jacobian_to_affine(x, y, z);
        assert_eq!(x_aff, expected_x, "multi-GPU scalar mul affine X mismatch");
        assert_eq!(y_aff, expected_y, "multi-GPU scalar mul affine Y mismatch");
    }

    println!("\nPerformance stats:");
    global_stats.print_summary();
    for (i, ctx) in contexts.iter().enumerate() {
        println!("Gpu {} stats:", i);
        ctx.stats.print_summary();
    }
}

#[test]
fn test_mod_add_boundary() {
    let (client_key, server_key) = gen_test_keys();
    println!("Keys generated. Running test_mod_add_boundary...");
    let ctx = FheContext::new(server_key, &client_key);

    let a = EncUint256::encrypt(u64_to_u256(1), &client_key);
    let b = EncUint256::encrypt(u64_to_u256(2), &client_key);
    let sum = fhe_ops::mod_add(&a, &b, &ctx);
    assert_eq!(sum.decrypt_using_context(&client_key, &ctx), u64_to_u256(3));

    let a2 = EncUint256::encrypt(p_minus_1(), &client_key);
    let b2 = EncUint256::encrypt(p_minus_2(), &client_key);
    let sum2 = fhe_ops::mod_add(&a2, &b2, &ctx);
    assert_eq!(sum2.decrypt_using_context(&client_key, &ctx), p_minus_3());

    let a3 = EncUint256::encrypt(p_minus_1(), &client_key);
    let b3 = EncUint256::encrypt(u64_to_u256(1), &client_key);
    let sum3 = fhe_ops::mod_add(&a3, &b3, &ctx);
    assert_eq!(sum3.decrypt_using_context(&client_key, &ctx), U256::ZERO);

    println!("\nPerformance stats:");
    ctx.stats.print_summary();
}

#[test]
fn test_mod_sub_boundary() {
    let (client_key, server_key) = gen_test_keys();
    println!("Keys generated. Running test_mod_sub_boundary...");
    let ctx = FheContext::new(server_key, &client_key);

    let a = EncUint256::encrypt(u64_to_u256(3), &client_key);
    let b = EncUint256::encrypt(u64_to_u256(1), &client_key);
    let diff = fhe_ops::mod_sub(&a, &b, &ctx);
    assert_eq!(
        diff.decrypt_using_context(&client_key, &ctx),
        u64_to_u256(2)
    );

    let a2 = EncUint256::encrypt(u64_to_u256(5), &client_key);
    let b2 = EncUint256::encrypt(p_minus_3(), &client_key);
    let diff2 = fhe_ops::mod_sub(&a2, &b2, &ctx);
    assert_eq!(
        diff2.decrypt_using_context(&client_key, &ctx),
        u64_to_u256(8)
    );

    let a3 = EncUint256::encrypt(U256::ZERO, &client_key);
    let b3 = EncUint256::encrypt(u64_to_u256(1), &client_key);
    let diff3 = fhe_ops::mod_sub(&a3, &b3, &ctx);
    assert_eq!(diff3.decrypt_using_context(&client_key, &ctx), p_minus_1());

    println!("\nPerformance stats:");
    ctx.stats.print_summary();
}

#[test]
fn test_mod_mul_boundary() {
    let (client_key, server_key) = gen_test_keys();
    println!("Keys generated. Running test_mod_mul_boundary...");
    let mut ctx = FheContext::new_without_precomputed_table(server_key, &client_key);

    let a = EncUint256::encrypt(u64_to_u256(3), &client_key);
    let b = EncUint256::encrypt(u64_to_u256(2), &client_key);
    let prod = fhe_ops::mod_mul(&a, &b, &ctx);
    assert_eq!(
        prod.decrypt_using_context(&client_key, &ctx),
        u64_to_u256(6)
    );

    ctx.stats = Stats::default();
    let pm1 = EncUint256::encrypt(p_minus_1(), &client_key);
    let prod2 = fhe_ops::mod_mul(&pm1, &pm1, &ctx);
    assert_eq!(
        prod2.decrypt_using_context(&client_key, &ctx),
        u64_to_u256(1)
    );

    println!("\nPerformance stats:");
    ctx.stats.print_summary();
}

#[cfg(feature = "gpu")]
#[test]
fn test_mod_mul_two_gpu_independent_jobs() {
    let Some((client_key, contexts)) =
        gen_multi_gpu_contexts(2, false, None, plaintext::DEFAULT_SCALAR_WINDOW_BITS)
    else {
        println!("Skipping test_mod_mul_two_gpu_independent_jobs: requires >= 2 GPUs");
        return;
    };

    let ctx0 = &contexts[0];
    let ctx1 = &contexts[1];

    let global_stats = Stats::default();

    let _timer = global_stats.time_scope("global_stats");

    let a0 = EncUint256::encrypt(u64_to_u256(3), &client_key);
    let b0 = EncUint256::encrypt(u64_to_u256(2), &client_key);
    let a1 = EncUint256::encrypt(p_minus_1(), &client_key);
    let b1 = EncUint256::encrypt(p_minus_1(), &client_key);

    let (res0, res1) = std::thread::scope(|scope| {
        let h0 = scope.spawn(|| fhe_ops::mod_mul(&a0, &b0, ctx0));
        let h1 = scope.spawn(|| fhe_ops::mod_mul(&a1, &b1, ctx1));
        (
            h0.join().expect("gpu0 mod_mul thread panicked"),
            h1.join().expect("gpu1 mod_mul thread panicked"),
        )
    });

    drop(_timer);

    assert_eq!(
        res0.decrypt_using_context(&client_key, ctx0),
        u64_to_u256(6)
    );
    assert_eq!(
        res1.decrypt_using_context(&client_key, ctx1),
        u64_to_u256(1)
    );

    println!("\nPerformance stats:");
    global_stats.print_summary();
}

#[cfg(feature = "gpu")]
#[test]
fn test_scalar_mul_multi_gpu() {
    run_scalar_mul_test_multi_gpu(4, plaintext::DEFAULT_SCALAR_WINDOW_BITS);
}

#[cfg(feature = "gpu")]
#[test]
fn test_scalar_mul_multi_gpu_window_8() {
    run_scalar_mul_test_multi_gpu(32, 8);
}
