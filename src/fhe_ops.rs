//! FHE-encrypted modular arithmetic and elliptic curve point operations.

use tfhe::integer::prelude::*;
use tfhe::integer::{RadixCiphertext, U256};

use crate::constants::*;
use crate::types::{
    EncUint256, FheContext, InternalBooleanBlock, InternalCiphertext, InternalServerKey,
    JacobianPoint,
};

#[cfg(feature = "gpu")]
use tfhe::integer::gpu::ciphertext::boolean_value::CudaBooleanBlock;
#[cfg(feature = "gpu")]
use tfhe::integer::gpu::ciphertext::CudaIntegerRadixCiphertext;
#[cfg(feature = "gpu")]
use tfhe::integer::gpu::ciphertext::CudaUnsignedRadixCiphertext;

/// Extends a radix ciphertext by adding trivial zero blocks at the MSB.
pub fn extend_radix(
    ct: &InternalCiphertext,
    num_blocks: usize,
    ctx: &FheContext,
) -> InternalCiphertext {
    let current_blocks = get_blocks_len(ct);

    if current_blocks >= num_blocks {
        return ct.duplicate(&ctx.server_key);
    }
    let mut expanded = ct.duplicate(&ctx.server_key);
    ctx.server_key
        .extend_radix_with_trivial_zero_blocks_msb_assign(
            &mut expanded,
            num_blocks - current_blocks,
        );
    expanded
}

/// Trims a radix ciphertext by keeping only the least significant `num_blocks`.
pub fn trim_radix(
    ct: &InternalCiphertext,
    num_blocks: usize,
    ctx: &FheContext,
) -> InternalCiphertext {
    let current_blocks = get_blocks_len(ct);

    if current_blocks <= num_blocks {
        return ct.duplicate(&ctx.server_key);
    }
    let mut trimmed = ct.duplicate(&ctx.server_key);
    ctx.server_key
        .trim_radix_blocks_msb(&mut trimmed, current_blocks - num_blocks);
    trimmed
}

/// Conditional selection (cmux): selects `true_val` if `condition` is true, else `false_val`.
pub fn cmux_uint256(
    condition: &InternalBooleanBlock,
    true_val: &EncUint256,
    false_val: &EncUint256,
    ctx: &FheContext,
) -> EncUint256 {
    let res =
        ctx.server_key
            .if_then_else_parallelized(condition, &true_val.cipher, &false_val.cipher);
    EncUint256 { cipher: res }
}

fn cmux_point(
    condition: &InternalBooleanBlock,
    true_point: &JacobianPoint,
    false_point: &JacobianPoint,
    ctx: &FheContext,
) -> JacobianPoint {
    JacobianPoint {
        x: cmux_uint256(condition, &true_point.x, &false_point.x, ctx),
        y: cmux_uint256(condition, &true_point.y, &false_point.y, ctx),
        z: cmux_uint256(condition, &true_point.z, &false_point.z, ctx),
    }
}

fn identity_point(ctx: &FheContext) -> JacobianPoint {
    let zero = EncUint256::constant(U256::ZERO, &ctx.server_key);
    JacobianPoint {
        x: zero.duplicate(ctx),
        y: zero.duplicate(ctx),
        z: zero,
    }
}

#[cfg(feature = "fast-debug")]
fn encrypt_plain_point(x: U256, y: U256, z: U256, ctx: &FheContext) -> JacobianPoint {
    let mut ex = EncUint256::encrypt(x, &ctx.client_key);
    let mut ey = EncUint256::encrypt(y, &ctx.client_key);
    let mut ez = EncUint256::encrypt(z, &ctx.client_key);

    ctx.server_key.ensure_cuda(&mut ex.cipher);
    ctx.server_key.ensure_cuda(&mut ey.cipher);
    ctx.server_key.ensure_cuda(&mut ez.cipher);

    JacobianPoint {
        x: ex,
        y: ey,
        z: ez,
    }
}

fn move_ciphertext_to_context(
    ct: &InternalCiphertext,
    src_ctx: &FheContext,
    dst_ctx: &FheContext,
) -> InternalCiphertext {
    match (ct, &dst_ctx.server_key) {
        (InternalCiphertext::Cpu(c), InternalServerKey::Cpu(_)) => {
            InternalCiphertext::Cpu(c.clone())
        }
        #[cfg(feature = "gpu")]
        (InternalCiphertext::Cpu(c), InternalServerKey::Cuda { streams, .. }) => {
            InternalCiphertext::Cuda(CudaUnsignedRadixCiphertext::from_radix_ciphertext(
                c, streams,
            ))
        }
        #[cfg(feature = "gpu")]
        (InternalCiphertext::Cuda(c), InternalServerKey::Cuda { streams, .. }) => {
            InternalCiphertext::Cuda(c.duplicate(streams))
        }
        #[cfg(feature = "gpu")]
        (InternalCiphertext::Cuda(c), InternalServerKey::Cpu(_)) => {
            let src_streams = match &src_ctx.server_key {
                InternalServerKey::Cuda { streams, .. } => streams,
                _ => panic!("GPU ciphertext source requires CUDA streams"),
            };
            InternalCiphertext::Cpu(c.to_radix_ciphertext(src_streams))
        }
    }
}

fn move_boolean_block_to_context(
    bit: &InternalBooleanBlock,
    src_ctx: &FheContext,
    dst_ctx: &FheContext,
) -> InternalBooleanBlock {
    match (bit, &dst_ctx.server_key) {
        (InternalBooleanBlock::Cpu(b), InternalServerKey::Cpu(_)) => {
            InternalBooleanBlock::Cpu(b.clone())
        }
        #[cfg(feature = "gpu")]
        (InternalBooleanBlock::Cpu(b), InternalServerKey::Cuda { streams, .. }) => {
            InternalBooleanBlock::Cuda(CudaBooleanBlock::from_boolean_block(b, streams))
        }
        #[cfg(feature = "gpu")]
        (InternalBooleanBlock::Cuda(b), InternalServerKey::Cuda { streams, .. }) => {
            InternalBooleanBlock::Cuda(b.duplicate(streams))
        }
        #[cfg(feature = "gpu")]
        (InternalBooleanBlock::Cuda(b), InternalServerKey::Cpu(_)) => {
            let src_streams = match &src_ctx.server_key {
                InternalServerKey::Cuda { streams, .. } => streams,
                _ => panic!("GPU boolean source requires CUDA streams"),
            };
            InternalBooleanBlock::Cpu(b.to_boolean_block(src_streams))
        }
    }
}

fn move_uint256_to_context(
    value: &EncUint256,
    src_ctx: &FheContext,
    dst_ctx: &FheContext,
) -> EncUint256 {
    EncUint256 {
        cipher: move_ciphertext_to_context(&value.cipher, src_ctx, dst_ctx),
    }
}

fn move_point_to_context(
    point: &JacobianPoint,
    src_ctx: &FheContext,
    dst_ctx: &FheContext,
) -> JacobianPoint {
    JacobianPoint {
        x: move_uint256_to_context(&point.x, src_ctx, dst_ctx),
        y: move_uint256_to_context(&point.y, src_ctx, dst_ctx),
        z: move_uint256_to_context(&point.z, src_ctx, dst_ctx),
    }
}

/// Computes (lhs + rhs) mod P under FHE.
pub fn mod_add(lhs: &EncUint256, rhs: &EncUint256, ctx: &FheContext) -> EncUint256 {
    let _timer = ctx.stats.time_scope("mod_add");

    // 1. Compute sum = lhs + rhs (extended by 2 blocks to ensure even count for GPU and hold overflow)
    // NUM_BLOCKS_256 is 128 (even). + 2 => 130 (even).
    let mut sum = extend_radix(&lhs.cipher, NUM_BLOCKS_256 + 2, ctx);

    let rhs_ext = extend_radix(&rhs.cipher, NUM_BLOCKS_256 + 2, ctx);

    ctx.server_key.add_assign_parallelized(&mut sum, &rhs_ext);

    // // 2. Compare sum >= P
    let p = secp256k1_p();
    let is_gt = ctx.server_key.scalar_ge_parallelized(&sum, p);

    // // 3. Subtract P if sum >= P
    let sum_sub = ctx.server_key.scalar_sub_parallelized(&sum, p);

    let res = ctx
        .server_key
        .if_then_else_parallelized(&is_gt, &sum_sub, &sum);

    let res_trim = trim_radix(&res, NUM_BLOCKS_256, ctx);

    EncUint256 { cipher: res_trim }
}

/// Computes (lhs - rhs) mod P under FHE.
pub fn mod_sub(lhs: &EncUint256, rhs: &EncUint256, ctx: &FheContext) -> EncUint256 {
    let _timer = ctx.stats.time_scope("mod_sub");
    let server_key = &ctx.server_key;
    let p = secp256k1_p();
    let mut sub = extend_radix(&lhs.cipher, NUM_BLOCKS_256 + 2, ctx);
    let rhs_ext = extend_radix(&rhs.cipher, NUM_BLOCKS_256 + 2, ctx);

    server_key.sub_assign_parallelized(&mut sub, &rhs_ext);

    // 1. Check if sub < P
    let is_overflow = server_key.scalar_ge_parallelized(&sub, p);

    let sub_add = server_key.scalar_add_parallelized(&sub, p);

    let res = server_key.if_then_else_parallelized(&is_overflow, &sub_add, &sub);

    let res_trim = trim_radix(&res, NUM_BLOCKS_256, ctx);

    EncUint256 { cipher: res_trim }
}

fn karatsuba_operand_blocks(num_blocks: usize) -> usize {
    if num_blocks % 2 == 0 {
        num_blocks
    } else {
        num_blocks + 1
    }
}

/// Recursive Karatsuba multiplication on radix ciphertexts.
///
/// `operand_blocks` is the logical operand width (2-bit blocks). The function
/// normalizes to an even block count and recursively splits until each direct
/// multiplication is at most 64 bits (`NUM_BLOCKS_64` blocks).
fn karatsuba_mul_recursive(
    lhs: &InternalCiphertext,
    rhs: &InternalCiphertext,
    operand_blocks: usize,
    ctx: &FheContext,
) -> InternalCiphertext {
    let server_key = &ctx.server_key;
    let n = karatsuba_operand_blocks(operand_blocks);
    let product_blocks = n * 2;

    if n <= NUM_BLOCKS_64 {
        let lhs_mul = extend_radix(lhs, product_blocks, ctx);
        let rhs_mul = extend_radix(rhs, product_blocks, ctx);
        return server_key.mul_parallelized(&lhs_mul, &rhs_mul);
    }

    let lhs_n = extend_radix(lhs, n, ctx);
    let rhs_n = extend_radix(rhs, n, ctx);
    let half = n / 2;

    let (lhs_low, lhs_high) = split_radix(lhs_n, half, ctx);
    let (rhs_low, rhs_high) = split_radix(rhs_n, half, ctx);

    let z0 = karatsuba_mul_recursive(&lhs_low, &rhs_low, half, ctx);
    let z2 = karatsuba_mul_recursive(&lhs_high, &rhs_high, half, ctx);

    let mut lhs_sum = extend_radix(&lhs_low, half + 1, ctx);
    let lhs_high_sum = extend_radix(&lhs_high, half + 1, ctx);
    server_key.add_assign_parallelized(&mut lhs_sum, &lhs_high_sum);

    let mut rhs_sum = extend_radix(&rhs_low, half + 1, ctx);
    let rhs_high_sum = extend_radix(&rhs_high, half + 1, ctx);
    server_key.add_assign_parallelized(&mut rhs_sum, &rhs_high_sum);

    let mut z1 = karatsuba_mul_recursive(&lhs_sum, &rhs_sum, half + 1, ctx);

    let z1_blocks = get_blocks_len(&z1);
    let z0_ext = extend_radix(&z0, z1_blocks, ctx);
    server_key.sub_assign_parallelized(&mut z1, &z0_ext);
    let z2_ext = extend_radix(&z2, z1_blocks, ctx);
    server_key.sub_assign_parallelized(&mut z1, &z2_ext);

    let mut t = extend_radix(&z0, product_blocks, ctx);

    let mut z1_shifted = extend_radix(&z1, product_blocks, ctx);
    server_key.scalar_left_shift_assign_parallelized(&mut z1_shifted, half * 2);
    server_key.add_assign_parallelized(&mut t, &z1_shifted);

    let mut z2_shifted = extend_radix(&z2, product_blocks, ctx);
    server_key.scalar_left_shift_assign_parallelized(&mut z2_shifted, n * 2);
    server_key.add_assign_parallelized(&mut t, &z2_shifted);

    t
}

/// Computes (lhs * rhs) mod P under FHE using Mersenne reduction.
pub fn mod_mul(lhs: &EncUint256, rhs: &EncUint256, ctx: &FheContext) -> EncUint256 {
    let _timer = ctx.stats.time_scope("mod_mul");

    let server_key = &ctx.server_key;

    // 1. Compute full product T = A * B (512 bits) with recursive Karatsuba.
    // Recursion bottoms out at 64-bit direct multiplications.
    let t = karatsuba_mul_recursive(&lhs.cipher, &rhs.cipher, NUM_BLOCKS_256, ctx);

    // 2. Mersenne Reduction Pass 1
    // Split T into High (upper 256 bits) and Low (lower 256 bits)
    let (low, high) = split_radix(t, NUM_BLOCKS_256, ctx);

    // res1 = high * C + low
    let c = secp256k1_c();
    // Extend high slightly to accommodate * C (C is ~33 bits).
    // 33 bits corresponds to ~17 blocks (2 bits/block). Use 20 for safety.
    const HIGH_EXTRA_BLOCKS: usize = 20;
    let mut high_ext = extend_radix(&high, NUM_BLOCKS_256 + HIGH_EXTRA_BLOCKS, ctx);
    server_key.scalar_mul_assign_parallelized(&mut high_ext, c);

    // Extend low to match high_ext size
    let high_ext_len = get_blocks_len(&high_ext);
    let mut low_ext = extend_radix(&low, high_ext_len, ctx);

    ctx.server_key
        .add_assign_parallelized(&mut low_ext, &high_ext);
    let t2 = low_ext; // ~290 bits

    // 3. Mersenne Reduction Pass 2
    let (low2, high2) = split_radix(t2, NUM_BLOCKS_256, ctx);

    // res2 = high2 * C + low2
    // high2 is small (~34 bits). * C (~33 bits) => ~67 bits.
    // 40 blocks cover 80 bits, which is sufficient.
    const HIGH2_TOTAL_BLOCKS: usize = 40;
    let mut high2_ext = extend_radix(&high2, HIGH2_TOTAL_BLOCKS, ctx);
    server_key.scalar_mul_assign_parallelized(&mut high2_ext, c);

    // Extend high2_ext to match low2 size (256 blocks) for addition.
    let low2_len = get_blocks_len(&low2);
    let high2_ext_len = get_blocks_len(&high2_ext);
    let mut target_blocks = std::cmp::max(low2_len, high2_ext_len) + 1;
    if target_blocks % 2 != 0 {
        target_blocks += 1;
    }

    let high2_ext_aligned = extend_radix(&high2_ext, target_blocks, ctx);
    let mut low2_ext = extend_radix(&low2, target_blocks, ctx);

    ctx.server_key
        .add_assign_parallelized(&mut low2_ext, &high2_ext_aligned);
    let sum = low2_ext;

    // 4. Final conditional subtraction
    let p = secp256k1_p();
    let is_gt = server_key.scalar_ge_parallelized(&sum, p);
    let sum_sub = server_key.scalar_sub_parallelized(&sum, p);
    let res = server_key.if_then_else_parallelized(&is_gt, &sum_sub, &sum);
    let res_trim = trim_radix(&res, NUM_BLOCKS_256, ctx);

    EncUint256 { cipher: res_trim }
}

// Helper to split radix ciphertext
fn split_radix(
    ct: InternalCiphertext,
    split_idx: usize,
    ctx: &FheContext,
) -> (InternalCiphertext, InternalCiphertext) {
    let total_blocks = get_blocks_len(&ct);

    if split_idx > total_blocks {
        panic!("Split index {} out of bounds {}", split_idx, total_blocks);
    }

    match ct {
        InternalCiphertext::Cpu(c) => {
            let (l, h) = c.blocks().split_at(split_idx);
            (
                InternalCiphertext::Cpu(RadixCiphertext::from(l.to_vec())),
                InternalCiphertext::Cpu(RadixCiphertext::from(h.to_vec())),
            )
        }
        #[cfg(feature = "gpu")]
        InternalCiphertext::Cuda(mut c) => {
            let streams = match &ctx.server_key {
                InternalServerKey::Cuda { streams, .. } => streams,
                _ => panic!("Mismatch: GPU ciphertext but CPU server key"),
            };

            // 1. High part: Duplicate full CT, shift right, then trim MSB.
            let mut high = c.duplicate(streams);
            let shift_bits = split_idx * 2;
            ctx.server_key.scalar_right_shift_assign_parallelized(
                &mut InternalCiphertext::Cuda(high.duplicate(streams)),
                shift_bits,
            );

            if let InternalServerKey::Cuda { key, streams } = &ctx.server_key {
                key.scalar_right_shift_assign(&mut high, shift_bits as u64, streams);
                if split_idx > 0 {
                    let trimmed_high = key.trim_radix_blocks_msb(&high, split_idx, streams);
                    high = trimmed_high;
                }
            } else {
                panic!("Mismatch");
            }

            // 2. Low part: Reuse `c`. Trim the MSB blocks.
            // Remove `total_blocks - split_idx` blocks from MSB.
            if total_blocks > split_idx {
                if let InternalServerKey::Cuda { key, streams } = &ctx.server_key {
                    let trimmed_low =
                        key.trim_radix_blocks_msb(&c, total_blocks - split_idx, streams);
                    c = trimmed_low;
                }
            }

            (InternalCiphertext::Cuda(c), InternalCiphertext::Cuda(high))
        }
    }
}

fn get_blocks_len(ct: &InternalCiphertext) -> usize {
    match ct {
        InternalCiphertext::Cpu(c) => c.blocks().len(),
        #[cfg(feature = "gpu")]
        InternalCiphertext::Cuda(c) => c.ciphertext.info.blocks.len(),
    }
}

/// Jacobian point doubling under FHE: computes 2 * P.
pub fn point_double(p: &JacobianPoint, ctx: &FheContext) -> JacobianPoint {
    let x1 = &p.x;
    let y1 = &p.y;

    let a = mod_mul(x1, x1, ctx);
    let b = mod_mul(y1, y1, ctx);
    let c = mod_mul(&b, &b, ctx);

    let t1 = mod_add(x1, &b, ctx);
    let t2 = mod_mul(&t1, &t1, ctx);
    let t3 = mod_sub(&t2, &a, ctx);
    let t4 = mod_sub(&t3, &c, ctx);
    let d = mod_add(&t4, &t4, ctx);

    let a2 = mod_add(&a, &a, ctx);
    let e = mod_add(&a2, &a, ctx);

    let f = mod_mul(&e, &e, ctx);

    let d2 = mod_add(&d, &d, ctx);
    let x3 = mod_sub(&f, &d2, ctx);

    let t5 = mod_sub(&d, &x3, ctx);
    let t6 = mod_mul(&e, &t5, ctx);

    let c2 = mod_add(&c, &c, ctx);
    let c4 = mod_add(&c2, &c2, ctx);
    let c8 = mod_add(&c4, &c4, ctx);
    let y3 = mod_sub(&t6, &c8, ctx);

    let t7 = mod_mul(y1, &p.z, ctx);
    let z3 = mod_add(&t7, &t7, ctx);

    JacobianPoint {
        x: x3,
        y: y3,
        z: z3,
    }
}

/// Jacobian point addition under FHE: computes P1 + P2.
pub fn point_add(p1: &JacobianPoint, p2: &JacobianPoint, ctx: &FheContext) -> JacobianPoint {
    #[cfg(feature = "fast-debug")]
    {
        let _timer = ctx.stats.time_scope("point_add_fast_debug");

        let x1 = p1.x.decrypt_using_context(&ctx.client_key, ctx);
        let y1 = p1.y.decrypt_using_context(&ctx.client_key, ctx);
        let z1 = p1.z.decrypt_using_context(&ctx.client_key, ctx);

        let x2 = p2.x.decrypt_using_context(&ctx.client_key, ctx);
        let y2 = p2.y.decrypt_using_context(&ctx.client_key, ctx);
        let z2 = p2.z.decrypt_using_context(&ctx.client_key, ctx);

        let (x3, y3, z3) = crate::plaintext::point_add(x1, y1, z1, x2, y2, z2);
        return encrypt_plain_point(x3, y3, z3, ctx);
    }

    #[cfg(not(feature = "fast-debug"))]
    {
        let z2_2 = mod_mul(&p2.z, &p2.z, ctx);
        let u1 = mod_mul(&p1.x, &z2_2, ctx);
        let z1_2 = mod_mul(&p1.z, &p1.z, ctx);
        let u2 = mod_mul(&p2.x, &z1_2, ctx);

        let z2_3 = mod_mul(&z2_2, &p2.z, ctx);
        let s1 = mod_mul(&p1.y, &z2_3, ctx);
        let z1_3 = mod_mul(&z1_2, &p1.z, ctx);
        let s2 = mod_mul(&p2.y, &z1_3, ctx);

        let h = mod_sub(&u2, &u1, ctx);
        let r = mod_sub(&s2, &s1, ctx);

        let h2 = mod_mul(&h, &h, ctx);
        let h3 = mod_mul(&h2, &h, ctx);
        let r2 = mod_mul(&r, &r, ctx);

        let u1h2 = mod_mul(&u1, &h2, ctx);
        let u1h2_2 = mod_add(&u1h2, &u1h2, ctx);

        let term1 = mod_sub(&r2, &h3, ctx);
        let x3 = mod_sub(&term1, &u1h2_2, ctx);

        let t1 = mod_sub(&u1h2, &x3, ctx);
        let t2 = mod_mul(&r, &t1, ctx);
        let t3 = mod_mul(&s1, &h3, ctx);
        let y3 = mod_sub(&t2, &t3, ctx);

        let t4 = mod_mul(&h, &p1.z, ctx);
        let z3 = mod_mul(&t4, &p2.z, ctx);

        JacobianPoint {
            x: x3,
            y: y3,
            z: z3,
        }
    }
}

/// Optimized Jacobian point addition with the generator G: computes P + G.
/// Assumes G = (Gx, Gy, 1).
pub fn point_add_g(p1: &JacobianPoint, ctx: &FheContext) -> JacobianPoint {
    let gx = EncUint256::constant(U256::from(GX_WORDS), &ctx.server_key);
    let gy = EncUint256::constant(U256::from(GY_WORDS), &ctx.server_key);

    // Since P2 = G and Z_G = 1:
    // U1 = X1 * Z_G^2 = X1 * 1 = X1
    // S1 = Y1 * Z_G^3 = Y1 * 1 = Y1
    let u1 = &p1.x;
    let s1 = &p1.y;

    let z1_2 = mod_mul(&p1.z, &p1.z, ctx);
    let u2 = mod_mul(&gx, &z1_2, ctx);

    let z1_3 = mod_mul(&z1_2, &p1.z, ctx);
    let s2 = mod_mul(&gy, &z1_3, ctx);

    let h = mod_sub(&u2, u1, ctx);
    let r = mod_sub(&s2, s1, ctx);

    let h2 = mod_mul(&h, &h, ctx);
    let h3 = mod_mul(&h2, &h, ctx);
    let r2 = mod_mul(&r, &r, ctx);

    let u1h2 = mod_mul(u1, &h2, ctx);
    let u1h2_2 = mod_add(&u1h2, &u1h2, ctx);

    let term1 = mod_sub(&r2, &h3, ctx);
    let x3 = mod_sub(&term1, &u1h2_2, ctx);

    let t1 = mod_sub(&u1h2, &x3, ctx);
    let t2 = mod_mul(&r, &t1, ctx);
    let t3 = mod_mul(s1, &h3, ctx);
    let y3 = mod_sub(&t2, &t3, ctx);

    let z3 = mod_mul(&h, &p1.z, ctx);

    JacobianPoint {
        x: x3,
        y: y3,
        z: z3,
    }
}

/// Scalar multiplication under FHE: computes k * G using precomputed tables.
///
/// This implementation relies on the global precomputed table from `plaintext::get_precomputed_table()`.
/// It processes encrypted windows of `ctx.scalar_window_bits` bits. For each window, it selects
/// the precomputed point `v * 2^(ctx.scalar_window_bits * i) * G`
/// using `select_from_table` (cmux tree) and adds it to the accumulator.
///
/// This requires one point addition (mixed) and one table lookup per window, but 0 point doublings.
pub fn scalar_multiplication(k_bits: &[InternalBooleanBlock], ctx: &FheContext) -> JacobianPoint {
    let _timer = ctx.stats.time_scope("scalar_mult");
    let window_bits = ctx.scalar_window_bits;
    let windows = k_bits
        .chunks(window_bits)
        .enumerate()
        .map(|(window_idx, chunk_bits)| (window_idx, chunk_bits));
    let (point, _) = scalar_multiplication_over_windows(windows, ctx);
    point
}

fn window_table_for_global_index<'a>(
    ctx: &'a FheContext,
    global_window_idx: usize,
) -> &'a Vec<(EncUint256, EncUint256)> {
    assert!(
        !ctx.precomputed_table.is_empty(),
        "precomputed table is empty; use FheContext::new(...) with table generation enabled"
    );
    assert_eq!(
        ctx.precomputed_table.len(),
        ctx.precomputed_window_indices.len(),
        "precomputed table/index metadata length mismatch"
    );
    let local_idx = ctx
        .precomputed_window_indices
        .binary_search(&global_window_idx)
        .unwrap_or_else(|_| {
            panic!(
                "missing precomputed window {global_window_idx} in current context; available windows: {:?}",
                ctx.precomputed_window_indices
            )
        });
    &ctx.precomputed_table[local_idx]
}

fn scalar_multiplication_over_windows<'a, I>(
    windows: I,
    ctx: &FheContext,
) -> (JacobianPoint, InternalBooleanBlock)
where
    I: IntoIterator<Item = (usize, &'a [InternalBooleanBlock])>,
{
    let zero_u256 = EncUint256::constant(U256::ZERO, &ctx.server_key);
    let one_u256 = EncUint256::constant(U256::ONE, &ctx.server_key);
    let zero_block = ctx.server_key.create_trivial_boolean_block(false);

    let mut res_x = zero_u256.duplicate(ctx);
    let mut res_y = zero_u256.duplicate(ctx);
    let mut res_z = zero_u256.duplicate(ctx);
    let mut has_any_nonzero = zero_block.duplicate(&ctx.server_key);

    let mut local_idx = 0usize;
    for (global_window_idx, chunk_bits) in windows.into_iter() {
        assert!(
            chunk_bits.len() <= ctx.scalar_window_bits,
            "chunk bits length {} exceeds configured scalar_window_bits {}",
            chunk_bits.len(),
            ctx.scalar_window_bits
        );
        let window_table = window_table_for_global_index(ctx, global_window_idx);
        assert_eq!(
            window_table.len(),
            1usize << ctx.scalar_window_bits,
            "precomputed table width mismatch: expected {} entries for {}-bit windows, got {}",
            1usize << ctx.scalar_window_bits,
            ctx.scalar_window_bits,
            window_table.len()
        );

        let _timer = ctx.stats.time_scope("select_from_table");
        let (tx, ty) = select_from_table(window_table, chunk_bits, ctx);
        drop(_timer);

        let mut val_is_nonzero = zero_block.duplicate(&ctx.server_key);
        for b in chunk_bits {
            ctx.server_key.boolean_bitor_assign(&mut val_is_nonzero, b);
        }
        ctx.server_key
            .boolean_bitor_assign(&mut has_any_nonzero, &val_is_nonzero);

        if local_idx == 0 {
            res_x = tx;
            res_y = ty;
            res_z = cmux_uint256(&val_is_nonzero, &one_u256, &zero_u256, ctx);
        } else {
            let curr_res = JacobianPoint {
                x: res_x.duplicate(ctx),
                y: res_y.duplicate(ctx),
                z: res_z.duplicate(ctx),
            };
            let added = point_add_mixed(&curr_res, &tx, &ty, ctx);
            res_x = cmux_uint256(&val_is_nonzero, &added.x, &curr_res.x, ctx);
            res_y = cmux_uint256(&val_is_nonzero, &added.y, &curr_res.y, ctx);
            res_z = cmux_uint256(&val_is_nonzero, &added.z, &curr_res.z, ctx);
        }
        local_idx += 1;
    }

    (
        JacobianPoint {
            x: res_x,
            y: res_y,
            z: res_z,
        },
        has_any_nonzero,
    )
}

/// Multi-GPU scalar multiplication.
///
/// `worker_contexts.len()` is the worker/GPU count.
/// `worker_contexts[0]` is the root context: input bits are assumed to be in this context,
/// and the final reduced result is returned in this context.
pub fn scalar_multiplication_multi_gpu(
    k_bits: &[InternalBooleanBlock],
    worker_contexts: &[FheContext],
) -> JacobianPoint {
    assert!(
        !worker_contexts.is_empty(),
        "worker_contexts must contain at least one context"
    );
    let root_ctx = &worker_contexts[0];
    let window_bits = root_ctx.scalar_window_bits;

    for (idx, ctx) in worker_contexts.iter().enumerate().skip(1) {
        assert_eq!(
            ctx.scalar_window_bits, window_bits,
            "worker context window mismatch at index {idx}: expected {window_bits}, got {}",
            ctx.scalar_window_bits
        );
    }

    let total_windows = k_bits.chunks(window_bits).len();
    if total_windows == 0 {
        return identity_point(root_ctx);
    }

    let worker_count = worker_contexts.len();
    let mut worker_windows: Vec<Vec<(usize, Vec<InternalBooleanBlock>)>> =
        (0..worker_count).map(|_| Vec::new()).collect();

    for (global_window_idx, chunk_bits) in k_bits.chunks(window_bits).enumerate() {
        let worker_idx = global_window_idx % worker_count;
        let worker_ctx = &worker_contexts[worker_idx];

        let mut local_bits = Vec::with_capacity(chunk_bits.len());
        for bit in chunk_bits {
            local_bits.push(move_boolean_block_to_context(bit, root_ctx, worker_ctx));
        }
        worker_windows[worker_idx].push((global_window_idx, local_bits));
    }

    let partials = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(worker_count);

        for (worker_idx, local_windows) in worker_windows.into_iter().enumerate() {
            let worker_ctx = &worker_contexts[worker_idx];
            handles.push(scope.spawn(move || {
                let windows_iter = local_windows
                    .iter()
                    .map(|(global_idx, bits)| (*global_idx, bits.as_slice()));
                let (partial_point, non_zero) =
                    scalar_multiplication_over_windows(windows_iter, worker_ctx);
                (worker_idx, partial_point, non_zero)
            }));
        }

        handles
            .into_iter()
            .map(|h| h.join().expect("worker thread panicked"))
            .collect::<Vec<_>>()
    });

    struct PartialState {
        point: JacobianPoint,
        non_zero: InternalBooleanBlock,
    }

    fn merge_partial_states(
        left_state: PartialState,
        right_state: PartialState,
        left_ctx: &FheContext,
        right_ctx: &FheContext,
    ) -> PartialState {
        let right_point_on_left = move_point_to_context(&right_state.point, right_ctx, left_ctx);
        let right_non_zero_on_left =
            move_boolean_block_to_context(&right_state.non_zero, right_ctx, left_ctx);

        let added = point_add(&left_state.point, &right_point_on_left, left_ctx);

        let init_path = cmux_point(
            &right_non_zero_on_left,
            &right_point_on_left,
            &left_state.point,
            left_ctx,
        );
        let add_path = cmux_point(&right_non_zero_on_left, &added, &left_state.point, left_ctx);
        let merged_point = cmux_point(&left_state.non_zero, &add_path, &init_path, left_ctx);

        let mut merged_non_zero = left_state.non_zero;
        left_ctx
            .server_key
            .boolean_bitor_assign(&mut merged_non_zero, &right_non_zero_on_left);

        PartialState {
            point: merged_point,
            non_zero: merged_non_zero,
        }
    }

    let mut states: Vec<Option<PartialState>> = (0..worker_count).map(|_| None).collect();
    for (worker_idx, partial_point, partial_non_zero) in partials {
        states[worker_idx] = Some(PartialState {
            point: partial_point,
            non_zero: partial_non_zero,
        });
    }

    // Tree reduction:
    // step=1:  (0,1), (2,3), (4,5), ...
    // step=2:  (0,2), (4,6), ...
    // step=4:  (0,4), ...
    let mut step = 1usize;
    while step < worker_count {
        let stride = step * 2;
        let mut round_jobs: Vec<(usize, usize, PartialState, PartialState)> = Vec::new();

        let mut left_idx = 0usize;
        while left_idx < worker_count {
            let right_idx = left_idx + step;
            if right_idx < worker_count {
                if states[right_idx].is_some() {
                    let left_state = states[left_idx]
                        .take()
                        .expect("left reduction state unexpectedly missing");
                    let right_state = states[right_idx]
                        .take()
                        .expect("right reduction state unexpectedly missing");
                    round_jobs.push((left_idx, right_idx, left_state, right_state));
                }
            }
            left_idx += stride;
        }

        // Parallelize this reduction round: each pair runs in its own thread.
        let merged_round = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(round_jobs.len());
            for (left_idx, right_idx, left_state, right_state) in round_jobs.into_iter() {
                let left_ctx = &worker_contexts[left_idx];
                let right_ctx = &worker_contexts[right_idx];
                handles.push(scope.spawn(move || {
                    let merged = merge_partial_states(left_state, right_state, left_ctx, right_ctx);
                    (left_idx, merged)
                }));
            }

            handles
                .into_iter()
                .map(|h| h.join().expect("tree reduction thread panicked"))
                .collect::<Vec<_>>()
        });

        for (left_idx, merged_state) in merged_round {
            states[left_idx] = Some(merged_state);
        }

        step = stride;
    }

    let root_state = states[0]
        .take()
        .expect("tree reduction produced no root state");
    root_state.point
}

/// Mixed point addition under FHE: computes P1 + (X2, Y2) where Z2=1.
pub fn point_add_mixed(
    p1: &JacobianPoint,
    x2: &EncUint256,
    y2: &EncUint256,
    ctx: &FheContext,
) -> JacobianPoint {
    #[cfg(feature = "fast-debug")]
    {
        let _timer = ctx.stats.time_scope("point_add_mixed_fast_debug");

        let x1 = p1.x.decrypt_using_context(&ctx.client_key, ctx);
        let y1 = p1.y.decrypt_using_context(&ctx.client_key, ctx);
        let z1 = p1.z.decrypt_using_context(&ctx.client_key, ctx);
        let x2_plain = x2.decrypt_using_context(&ctx.client_key, ctx);
        let y2_plain = y2.decrypt_using_context(&ctx.client_key, ctx);

        let (x3, y3, z3) = crate::plaintext::point_add_mixed(x1, y1, z1, x2_plain, y2_plain);
        return encrypt_plain_point(x3, y3, z3, ctx);
    }

    #[cfg(not(feature = "fast-debug"))]
    {
        let u1 = &p1.x;
        let s1 = &p1.y;

        let z1_2 = mod_mul(&p1.z, &p1.z, ctx);
        let u2 = mod_mul(x2, &z1_2, ctx);

        let z1_3 = mod_mul(&z1_2, &p1.z, ctx);
        let s2 = mod_mul(y2, &z1_3, ctx);

        let h = mod_sub(&u2, &u1, ctx);
        let r = mod_sub(&s2, &s1, ctx);

        let h2 = mod_mul(&h, &h, ctx);
        let h3 = mod_mul(&h2, &h, ctx);
        let r2 = mod_mul(&r, &r, ctx);

        let u1h2 = mod_mul(&u1, &h2, ctx);
        let u1h2_2 = mod_add(&u1h2, &u1h2, ctx);

        let term1 = mod_sub(&r2, &h3, ctx);
        let x3 = mod_sub(&term1, &u1h2_2, ctx);

        let t1 = mod_sub(&u1h2, &x3, ctx);
        let t2 = mod_mul(&r, &t1, ctx);
        let t3 = mod_mul(&s1, &h3, ctx);
        let y3 = mod_sub(&t2, &t3, ctx);

        let z3 = mod_mul(&h, &p1.z, ctx);

        JacobianPoint {
            x: x3,
            y: y3,
            z: z3,
        }
    }
}

/// Helper to select from table using bits
/// Use LSB-first recursion: bits are [b0, b1, ..., bk].
/// bk (last bit) is the MSB of the current range and splits the table.
fn select_from_table(
    table: &[(EncUint256, EncUint256)],
    bits: &[InternalBooleanBlock],
    ctx: &FheContext,
) -> (EncUint256, EncUint256) {
    assert!(
        !table.is_empty(),
        "select_from_table: table cannot be empty"
    );
    assert!(
        table.len().is_power_of_two(),
        "select_from_table: table length must be power of two, got {}",
        table.len()
    );
    assert!(
        bits.len() <= table.len().ilog2() as usize,
        "select_from_table: bits length {} exceeds index width {} for table length {}",
        bits.len(),
        table.len().ilog2(),
        table.len()
    );

    if bits.is_empty() {
        return (table[0].0.duplicate(ctx), table[0].1.duplicate(ctx));
    }

    let len = bits.len();
    let bit = &bits[len - 1]; // MSB is at the end of the slice for Little Endian chunk
    let rest_bits = &bits[0..len - 1];

    let mid = table.len() / 2;
    let (low_x, low_y) = select_from_table(&table[..mid], rest_bits, ctx);
    let (high_x, high_y) = select_from_table(&table[mid..], rest_bits, ctx);

    let res_x = cmux_uint256(bit, &high_x, &low_x, ctx);
    let res_y = cmux_uint256(bit, &high_y, &low_y, ctx);
    (res_x, res_y)
}
