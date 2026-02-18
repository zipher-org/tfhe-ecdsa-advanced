//! Plaintext (non-encrypted) implementations of secp256k1 modular arithmetic and point
//! operations. These serve as reference implementations for verifying the FHE-encrypted
//! counterparts.

use crate::constants::{GX_WORDS, GY_WORDS, P_WORDS};
use std::sync::OnceLock;
use tfhe::integer::U256;
use tfhe::integer::U512;

pub fn words_to_u256(words: &[u64]) -> U256 {
    let mut arr = [0u64; 4];
    for (i, &w) in words.iter().enumerate().take(4) {
        arr[i] = w;
    }
    U256::from(arr)
}

pub fn u256_to_words(val: U256) -> Vec<u64> {
    let mask_128 = U256::from(u128::MAX);
    let low_val = val & mask_128;
    let high_val = val >> 128u32;

    let low = u128::try_from(low_val).unwrap();
    let high = u128::try_from(high_val).unwrap();

    vec![
        low as u64,
        (low >> 64) as u64,
        high as u64,
        (high >> 64) as u64,
    ]
}

pub fn get_p() -> U256 {
    words_to_u256(&P_WORDS)
}

fn u256_to_u512(val: U256) -> U512 {
    let mut bytes = [0u8; 64];
    // Copy 32 bytes from val to start of bytes
    val.copy_to_le_byte_slice(&mut bytes[0..32]);
    let mut res = U512::ZERO;
    res.copy_from_le_byte_slice(&bytes);
    res
}

fn u512_to_u256(val: U512) -> U256 {
    let mut bytes = [0u8; 64];
    val.copy_to_le_byte_slice(&mut bytes);
    let mut res = U256::ZERO;
    res.copy_from_le_byte_slice(&bytes[0..32]);
    res
}

/// Computes (a + b) mod P.
pub fn mod_add(a: U256, b: U256) -> U256 {
    let p = get_p();
    // overflowing_add replacement
    let sum = a + b; // Wrapping add
    let overflow = sum < a;

    if overflow || sum >= p {
        sum.wrapping_sub(p)
    } else {
        sum
    }
}

/// Computes (a - b) mod P.
pub fn mod_sub(a: U256, b: U256) -> U256 {
    let p = get_p();
    if a >= b {
        a - b
    } else {
        let diff = b - a;
        p - diff
    }
}

/// Computes (a * b) mod P.
pub fn mod_mul(a: U256, b: U256) -> U256 {
    let p = get_p();
    let a_512 = u256_to_u512(a);
    let b_512 = u256_to_u512(b);
    let p_512 = u256_to_u512(p);

    let prod = a_512 * b_512;
    let rem = prod % p_512;
    u512_to_u256(rem)
}

/// Modular exponentiation: base^exp mod P.
pub fn mod_pow(base: U256, exp: U256) -> U256 {
    let mut res = U256::ONE;
    let mut b = base;
    let mut e = exp;

    while e > U256::ZERO {
        if (e & U256::ONE) == U256::ONE {
            res = mod_mul(res, b);
        }
        b = mod_mul(b, b);
        e >>= 1u32; // Cast to u32
    }
    res
}

/// Jacobian point doubling: computes 2 * (X1, Y1, Z1).
pub fn point_double(x1: U256, y1: U256, z1: U256) -> (U256, U256, U256) {
    let a = mod_mul(x1, x1);
    let b = mod_mul(y1, y1);
    let c = mod_mul(b, b);

    let t1 = mod_add(x1, b);
    let t2 = mod_mul(t1, t1);
    let t3 = mod_sub(t2, a);
    let t4 = mod_sub(t3, c);
    let d = mod_add(t4, t4);

    let a2 = mod_add(a, a);
    let e = mod_add(a2, a);

    let f = mod_mul(e, e);

    let d2 = mod_add(d, d);
    let x3 = mod_sub(f, d2);

    let t5 = mod_sub(d, x3);
    let t6 = mod_mul(e, t5);

    let c2 = mod_add(c, c);
    let c4 = mod_add(c2, c2);
    let c8 = mod_add(c4, c4);
    let y3 = mod_sub(t6, c8);

    let t7 = mod_mul(y1, z1);
    let z3 = mod_add(t7, t7);

    (x3, y3, z3)
}

/// Jacobian point addition: computes (X1, Y1, Z1) + (X2, Y2, Z2).
pub fn point_add(x1: U256, y1: U256, z1: U256, x2: U256, y2: U256, z2: U256) -> (U256, U256, U256) {
    // Check for point at infinity inputs
    // If P1 is infinity (Z1=0), return P2
    if z1 == U256::ZERO {
        return (x2, y2, z2);
    }
    // If P2 is infinity (Z2=0), return P1
    if z2 == U256::ZERO {
        return (x1, y1, z1);
    }

    let z2_2 = mod_mul(z2, z2);
    let u1 = mod_mul(x1, z2_2);
    let z1_2 = mod_mul(z1, z1);
    let u2 = mod_mul(x2, z1_2);

    let z2_3 = mod_mul(z2_2, z2);
    let s1 = mod_mul(y1, z2_3);
    let z1_3 = mod_mul(z1_2, z1);
    let s2 = mod_mul(y2, z1_3);

    if u1 == u2 {
        if s1 == s2 {
            // Points are equal, use point doubling
            return point_double(x1, y1, z1);
        } else {
            // Points are inverse, return infinity
            return (U256::ZERO, U256::ZERO, U256::ZERO);
        }
    }

    let h = mod_sub(u2, u1);
    let r = mod_sub(s2, s1);

    let h2 = mod_mul(h, h);
    let h3 = mod_mul(h2, h);
    let r2 = mod_mul(r, r);

    let u1h2 = mod_mul(u1, h2);
    let u1h2_2 = mod_add(u1h2, u1h2);

    let term1 = mod_sub(r2, h3);
    let x3 = mod_sub(term1, u1h2_2);

    let t1 = mod_sub(u1h2, x3);
    let t2 = mod_mul(r, t1);
    let t3 = mod_mul(s1, h3);
    let y3 = mod_sub(t2, t3);

    let t4 = mod_mul(h, z1);
    let z3 = mod_mul(t4, z2);

    (x3, y3, z3)
}

/// Optimized point addition with the generator G: computes (X1, Y1, Z1) + G.
pub fn point_add_g(x1: U256, y1: U256, z1: U256) -> (U256, U256, U256) {
    if z1 == U256::ZERO {
        let gx = words_to_u256(&GX_WORDS);
        let gy = words_to_u256(&GY_WORDS);
        return (gx, gy, U256::ONE);
    }

    let gx = words_to_u256(&GX_WORDS);
    let gy = words_to_u256(&GY_WORDS);

    // Since Z_G = 1: U1 = X1, S1 = Y1.
    let u1 = x1;
    let s1 = y1;

    let z1_2 = mod_mul(z1, z1);
    let u2 = mod_mul(gx, z1_2);

    let z1_3 = mod_mul(z1_2, z1);
    let s2 = mod_mul(gy, z1_3);

    if u1 == u2 {
        if s1 == s2 {
            return point_double(x1, y1, z1);
        } else {
            return (U256::ZERO, U256::ZERO, U256::ZERO);
        }
    }

    let h = mod_sub(u2, u1);
    let r = mod_sub(s2, s1);

    let h2 = mod_mul(h, h);
    let h3 = mod_mul(h2, h);
    let r2 = mod_mul(r, r);

    let u1h2 = mod_mul(u1, h2);
    let u1h2_2 = mod_add(u1h2, u1h2);

    let term1 = mod_sub(r2, h3);
    let x3 = mod_sub(term1, u1h2_2);

    let t1 = mod_sub(u1h2, x3);
    let t2 = mod_mul(r, t1);
    let t3 = mod_mul(s1, h3);
    let y3 = mod_sub(t2, t3);

    let z3 = mod_mul(h, z1);

    (x3, y3, z3)
}

/// Mixed point addition: computes (X1, Y1, Z1) + (X2, Y2) where Z2=1.
/// Saves multiplications by Z2^2 and Z2^3.
pub fn point_add_mixed(x1: U256, y1: U256, z1: U256, x2: U256, y2: U256) -> (U256, U256, U256) {
    if z1 == U256::ZERO {
        return (x2, y2, U256::ONE);
    }

    let u1 = x1;
    let s1 = y1;

    let z1_2 = mod_mul(z1, z1);
    let u2 = mod_mul(x2, z1_2);

    let z1_3 = mod_mul(z1_2, z1);
    let s2 = mod_mul(y2, z1_3);

    if u1 == u2 {
        if s1 == s2 {
            return point_double(x1, y1, z1);
        } else {
            return (U256::ZERO, U256::ZERO, U256::ZERO);
        }
    }

    let h = mod_sub(u2, u1);
    let r = mod_sub(s2, s1);

    let h2 = mod_mul(h, h);
    let h3 = mod_mul(h2, h);
    let r2 = mod_mul(r, r);

    let u1h2 = mod_mul(u1, h2);
    let u1h2_2 = mod_add(u1h2, u1h2);

    let term1 = mod_sub(r2, h3);
    let x3 = mod_sub(term1, u1h2_2);

    let t1 = mod_sub(u1h2, x3);
    let t2 = mod_mul(r, t1);
    let t3 = mod_mul(s1, h3);
    let y3 = mod_sub(t2, t3);

    let z3 = mod_mul(h, z1);

    (x3, y3, z3)
}

pub const SCALAR_TOTAL_BITS: usize = 256;
pub const DEFAULT_SCALAR_WINDOW_BITS: usize = 4;

pub type WindowTable = Vec<(U256, U256)>;
// entry [i][v] corresponds to v * (2^(window_bits * i)) * G
pub type PrecomputedTable = Vec<WindowTable>;

static G_PRECOMPUTED_4: OnceLock<PrecomputedTable> = OnceLock::new();
static G_PRECOMPUTED_8: OnceLock<PrecomputedTable> = OnceLock::new();

pub fn ensure_supported_scalar_window_bits(window_bits: usize) {
    assert!(
        matches!(window_bits, 4 | 8),
        "unsupported scalar window bits: {window_bits}. Supported values are 4 and 8"
    );
    assert!(
        SCALAR_TOTAL_BITS % window_bits == 0,
        "scalar total bits ({SCALAR_TOTAL_BITS}) must be divisible by window bits ({window_bits})"
    );
}

pub fn scalar_window_count(window_bits: usize) -> usize {
    ensure_supported_scalar_window_bits(window_bits);
    SCALAR_TOTAL_BITS / window_bits
}

pub fn scalar_window_table_len(window_bits: usize) -> usize {
    ensure_supported_scalar_window_bits(window_bits);
    1usize << window_bits
}

fn generate_window_table_from_base(
    base_point: (U256, U256, U256),
    table_len: usize,
) -> WindowTable {
    let mut window = vec![(U256::ZERO, U256::ZERO); table_len];
    window[0] = (U256::ZERO, U256::ZERO);
    if table_len == 1 {
        return window;
    }

    let (cbx, cby) = jacobian_to_affine(base_point.0, base_point.1, base_point.2);
    window[1] = (cbx, cby);

    let mut running_point = base_point;
    for v in 2..table_len {
        running_point =
            point_add_mixed(running_point.0, running_point.1, running_point.2, cbx, cby);
        let (ax, ay) = jacobian_to_affine(running_point.0, running_point.1, running_point.2);
        window[v] = (ax, ay);
    }

    window
}

/// Generates the precomputed table for the generator G.
/// This table allows scalar multiplication without point doubling at runtime.
fn generate_precomputed_table(window_bits: usize) -> PrecomputedTable {
    ensure_supported_scalar_window_bits(window_bits);
    let gx = words_to_u256(&GX_WORDS);
    let gy = words_to_u256(&GY_WORDS);

    let total_windows = scalar_window_count(window_bits);
    let table_len = scalar_window_table_len(window_bits);

    // Initial point P = 1 * 2^(window_bits * 0) * G = G
    let mut current_base_point = (gx, gy, U256::ONE);
    let mut base_points = Vec::with_capacity(total_windows);

    for _ in 0..total_windows {
        base_points.push(current_base_point.clone());
        // Prepare next base point:
        // (2^(window_bits * (i + 1)) * G) = 2^window_bits * (2^(window_bits * i) * G)
        for _ in 0..window_bits {
            current_base_point = point_double(
                current_base_point.0,
                current_base_point.1,
                current_base_point.2,
            );
        }
    }

    let max_workers = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(1);
    let worker_count = max_workers.min(total_windows).max(1);
    if worker_count == 1 {
        return base_points
            .into_iter()
            .map(|base_point| generate_window_table_from_base(base_point, table_len))
            .collect();
    }

    let chunk_size = (total_windows + worker_count - 1) / worker_count;
    let partials = std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for start in (0..total_windows).step_by(chunk_size) {
            let end = (start + chunk_size).min(total_windows);
            let bases = &base_points[start..end];
            handles.push(scope.spawn(move || {
                let windows = bases
                    .iter()
                    .map(|base_point| {
                        generate_window_table_from_base(base_point.clone(), table_len)
                    })
                    .collect::<Vec<_>>();
                (start, windows)
            }));
        }

        handles
            .into_iter()
            .map(|h| h.join().expect("precompute worker thread panicked"))
            .collect::<Vec<_>>()
    });

    let mut table = vec![Vec::new(); total_windows];
    for (start, windows) in partials {
        for (offset, window) in windows.into_iter().enumerate() {
            table[start + offset] = window;
        }
    }
    table
}

pub fn get_precomputed_table() -> &'static PrecomputedTable {
    get_precomputed_table_with_window_bits(DEFAULT_SCALAR_WINDOW_BITS)
}

pub fn get_precomputed_table_with_window_bits(window_bits: usize) -> &'static PrecomputedTable {
    match window_bits {
        4 => G_PRECOMPUTED_4.get_or_init(|| generate_precomputed_table(4)),
        8 => G_PRECOMPUTED_8.get_or_init(|| generate_precomputed_table(8)),
        _ => {
            ensure_supported_scalar_window_bits(window_bits);
            unreachable!()
        }
    }
}

/// Scalar multiplication: computes k * G using precomputed tables.
///
/// This implementation relies on a precomputed table of multiples of G using
/// the default window size (`DEFAULT_SCALAR_WINDOW_BITS`).
pub fn scalar_multiplication(k: U256) -> (U256, U256, U256) {
    scalar_multiplication_with_window_bits(k, DEFAULT_SCALAR_WINDOW_BITS)
}

/// Scalar multiplication: computes k * G using precomputed tables with a
/// configurable window size (`window_bits`).
///
/// This avoids point doubling entirely during the scalar multiplication call,
/// replacing it with distinct point additions.
pub fn scalar_multiplication_with_window_bits(k: U256, window_bits: usize) -> (U256, U256, U256) {
    ensure_supported_scalar_window_bits(window_bits);
    let table = get_precomputed_table_with_window_bits(window_bits);
    let total_windows = scalar_window_count(window_bits);
    let window_mask = (U256::ONE << window_bits as u32) - U256::ONE;

    let mut res_x = U256::ZERO; // Infinity
    let mut res_y = U256::ZERO;
    let mut res_z = U256::ZERO;

    let mut is_started = false;

    for i in 0..total_windows {
        let shift = i * window_bits;
        let chunk = (k >> shift as u32) & window_mask;
        let val = u256_to_words(chunk)[0] as usize;

        if val > 0 {
            // Retrieve P = val * 2^(window_bits * i) * G
            let (px, py) = table[i][val];

            if !is_started {
                res_x = px;
                res_y = py;
                res_z = U256::ONE;
                is_started = true;
            } else {
                // Add P to accumulator
                let (nx, ny, nz) = point_add_mixed(res_x, res_y, res_z, px, py);
                res_x = nx;
                res_y = ny;
                res_z = nz;
            }
        }
    }

    if !is_started {
        return (U256::ZERO, U256::ZERO, U256::ZERO);
    }

    (res_x, res_y, res_z)
}

pub fn int_to_u256(val: &[u8; 32]) -> U256 {
    let mut words = [0u64; 4];
    // Big endian to little endian words
    for i in 0..4 {
        let start = (3 - i) * 8;
        let chunk = &val[start..start + 8];
        let mut w = 0u64;
        for (j, &b) in chunk.iter().enumerate() {
            w |= (b as u64) << ((7 - j) * 8);
        }
        words[i] = w;
    }
    U256::from(words)
}

/// x = X / Z^2
/// y = Y / Z^3
pub fn jacobian_to_affine(x: U256, y: U256, z: U256) -> (U256, U256) {
    if z == U256::ZERO {
        return (U256::ZERO, U256::ZERO);
    }
    let p = get_p();
    let p_minus_2 = p - U256::from(2u64);
    let z_inv = mod_pow(z, p_minus_2);
    let z_inv2 = mod_mul(z_inv, z_inv);
    let z_inv3 = mod_mul(z_inv2, z_inv);
    let x_aff = mod_mul(x, z_inv2);
    let y_aff = mod_mul(y, z_inv3);
    (x_aff, y_aff)
}
