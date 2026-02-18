//! Plaintext arithmetic and point operation tests.
//!
//! These tests are fast (no FHE key generation) and verify the correctness of the
//! plaintext reference implementation against known secp256k1 values.

use tfhe::integer::U256;
use tfhe_ecdsa_rs::constants::{secp256k1_p, GX_WORDS, GY_WORDS};
use tfhe_ecdsa_rs::plaintext;

use crate::common::*;

mod common;

fn u64_to_u256(val: u64) -> U256 {
    U256::from(val)
}

#[test]
fn test_mod_add_basic() {
    // 1 + 2 = 3
    let a = u64_to_u256(1);
    let b = u64_to_u256(2);
    let res = plaintext::mod_add(a, b);
    assert_eq!(res, u64_to_u256(3));

    // (P-1) + (P-2) mod P = P-3 (wraps around P).
    let res2 = plaintext::mod_add(p_minus_1(), p_minus_2());
    assert_eq!(res2, p_minus_3());

    // (P-1) + 1 mod P = 0 (exact boundary).
    let one = u64_to_u256(1);
    let res3 = plaintext::mod_add(p_minus_1(), one);
    assert_eq!(res3, U256::ZERO);

    // (P-1) + (P-1) mod P = P-2.
    let res4 = plaintext::mod_add(p_minus_1(), p_minus_1());
    assert_eq!(res4, p_minus_2());
}

#[test]
fn test_mod_sub_basic() {
    // 3 - 1 = 2.
    let a = u64_to_u256(3);
    let b = u64_to_u256(1);
    let res = plaintext::mod_sub(a, b);
    assert_eq!(res, u64_to_u256(2));

    // (P-1) - (P-2) = 1.
    let res2 = plaintext::mod_sub(p_minus_1(), p_minus_2());
    assert_eq!(res2, u64_to_u256(1));

    // 5 - (P-3) mod P = 8 (wraps through zero).
    let five = u64_to_u256(5);
    let res3 = plaintext::mod_sub(five, p_minus_3());
    assert_eq!(res3, u64_to_u256(8));

    // 0 - 1 mod P = P-1.
    let zero = U256::ZERO;
    let one = u64_to_u256(1);
    let res4 = plaintext::mod_sub(zero, one);
    assert_eq!(res4, p_minus_1());
}

#[test]
fn test_mod_mul_large() {
    // (P-1)^2 mod P = 1 (since P-1 ≡ -1 mod P).
    let res = plaintext::mod_mul(p_minus_1(), p_minus_1());
    assert_eq!(res, U256::ONE);

    // (P-1) * 2 mod P = P-2.
    let two = u64_to_u256(2);
    let res2 = plaintext::mod_mul(p_minus_1(), two);
    assert_eq!(res2, p_minus_2());

    // 3 * 2 = 6.
    let three = u64_to_u256(3);
    let res3 = plaintext::mod_mul(three, two);
    assert_eq!(res3, u64_to_u256(6));
}

#[test]
fn test_p_constants() {
    let p = secp256k1_p();
    let pm1 = p_minus_1();
    assert!(pm1 < p, "p_minus_1 should be < P");
    let sum = plaintext::mod_add(pm1, U256::ONE);
    assert_eq!(sum, U256::ZERO, "P-1 + 1 mod P should be 0");
    // mod_add uses < P logic.
    // Let's check raw addition
    let raw_sum = pm1 + U256::ONE;
    assert_eq!(raw_sum, p, "p_minus_1 + 1 should be P");
}

#[test]
fn test_double_and_add() {
    let gx = plaintext::words_to_u256(&GX_WORDS);
    let gy = plaintext::words_to_u256(&GY_WORDS);
    let z1 = U256::ONE;

    // 2G
    let (x2, y2, z2) = plaintext::point_double(gx, gy, z1);

    // 3G = 2G + G
    let (x3, y3, z3) = plaintext::point_add(x2, y2, z2, gx, gy, z1);

    // Optimized 3G = 2G + G
    let (x3_opt, y3_opt, z3_opt) = plaintext::point_add_g(x2, y2, z2);

    assert_eq!(
        x3, x3_opt,
        "3G.X mismatch between point_add and point_add_g"
    );
    assert_eq!(
        y3, y3_opt,
        "3G.Y mismatch between point_add and point_add_g"
    );
    assert_eq!(
        z3, z3_opt,
        "3G.Z mismatch between point_add and point_add_g"
    );
}

#[test]
fn test_full_ecdsa_pubkey_deriv() {
    use k256::elliptic_curve::ops::MulByGenerator;
    use k256::elliptic_curve::sec1::ToEncodedPoint;
    use k256::elliptic_curve::Field;
    use k256::{ProjectivePoint, Scalar};
    use rand::rngs::OsRng;

    // Generate a random private key (scalar) using k256
    let scalar = Scalar::random(&mut OsRng);
    let scalar_bytes = scalar.to_bytes();

    let d = plaintext::int_to_u256(&scalar_bytes.into());

    // Compute expected public key using k256
    let expected_pub = ProjectivePoint::mul_by_generator(&scalar).to_affine();
    let expected_pub_encoded = expected_pub.to_encoded_point(false); // Uncompressed

    // Extract X and Y from k256 result
    // Encoded point is 0x04 || X (32 bytes) || Y (32 bytes)
    let bytes = expected_pub_encoded.as_bytes();
    assert_eq!(bytes[0], 0x04, "Expected uncompressed key");
    let mut x_bytes = [0u8; 32];
    let mut y_bytes = [0u8; 32];
    x_bytes.copy_from_slice(&bytes[1..33]);
    y_bytes.copy_from_slice(&bytes[33..65]);

    let expected_x = plaintext::int_to_u256(&x_bytes);
    let expected_y = plaintext::int_to_u256(&y_bytes);

    // Compute public key using our implementation
    let (x_jac, y_jac, z_jac) = plaintext::scalar_multiplication(d);
    let (x_aff, y_aff) = plaintext::jacobian_to_affine(x_jac, y_jac, z_jac);

    assert_eq!(x_aff, expected_x, "Public key X mismatch");
    assert_eq!(y_aff, expected_y, "Public key Y mismatch");
}

#[test]
fn test_full_ecdsa_pubkey_deriv_window_8() {
    use k256::elliptic_curve::ops::MulByGenerator;
    use k256::elliptic_curve::sec1::ToEncodedPoint;
    use k256::elliptic_curve::Field;
    use k256::{ProjectivePoint, Scalar};
    use rand::rngs::OsRng;

    let scalar = Scalar::random(&mut OsRng);
    let scalar_bytes = scalar.to_bytes();
    let d = plaintext::int_to_u256(&scalar_bytes.into());

    let expected_pub = ProjectivePoint::mul_by_generator(&scalar).to_affine();
    let expected_pub_encoded = expected_pub.to_encoded_point(false);

    let bytes = expected_pub_encoded.as_bytes();
    assert_eq!(bytes[0], 0x04, "Expected uncompressed key");
    let mut x_bytes = [0u8; 32];
    let mut y_bytes = [0u8; 32];
    x_bytes.copy_from_slice(&bytes[1..33]);
    y_bytes.copy_from_slice(&bytes[33..65]);

    let expected_x = plaintext::int_to_u256(&x_bytes);
    let expected_y = plaintext::int_to_u256(&y_bytes);

    let (x_jac, y_jac, z_jac) = plaintext::scalar_multiplication_with_window_bits(d, 8);
    let (x_aff, y_aff) = plaintext::jacobian_to_affine(x_jac, y_jac, z_jac);

    assert_eq!(x_aff, expected_x, "8-bit window public key X mismatch");
    assert_eq!(y_aff, expected_y, "8-bit window public key Y mismatch");
}
