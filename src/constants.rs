use tfhe::integer::U256;

/// Number of 2-bit blocks in a 64-bit TFHE ciphertext.
pub const NUM_BLOCKS_64: usize = 32;

/// Number of 2-bit blocks for a 256-bit integer (256/2 = 128).
pub const NUM_BLOCKS_256: usize = 128;

/// Number of 2-bit blocks for a 512-bit integer (multiplication result).
pub const NUM_BLOCKS_512: usize = 256;

/// P = 2^256 - 2^32 - 977
pub const P_WORDS: [u64; 4] = [
    0xFFFFFFFEFFFFFC2F,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
    0xFFFFFFFFFFFFFFFF,
];

/// c = 2^32 + 977 (0x1000003D1)
pub const C_WORDS: [u64; 4] = [0x1000003D1, 0, 0, 0];

/// Generator point G x-coordinate.
pub const GX_WORDS: [u64; 4] = [
    0x59F2815B16F81798,
    0x029BFCDB2DCE28D9,
    0x55A06295CE870B07,
    0x79BE667EF9DCBBAC,
];

/// Generator point G y-coordinate.
pub const GY_WORDS: [u64; 4] = [
    0x9C47D08FFB10D4B8,
    0xFD17B448A6855419,
    0x5DA4FBFC0E1108A8,
    0x483ADA7726A3C465,
];

pub fn u256_from_hex_string(s: &str) -> U256 {
    let mut res = U256::ZERO;

    for c in s.chars() {
        // Simple hex parsing
        let val = if c >= '0' && c <= '9' {
            c as u8 - b'0'
        } else if c >= 'a' && c <= 'f' {
            c as u8 - b'a' + 10
        } else if c >= 'A' && c <= 'F' {
            c as u8 - b'A' + 10
        } else {
            0
        };
        res = (res << 4u32) + U256::from(val);
    }
    res
}

pub fn secp256k1_p() -> U256 {
    U256::from(P_WORDS)
}

pub fn secp256k1_c() -> U256 {
    U256::from(C_WORDS)
}

pub fn secp256k1_gx() -> U256 {
    u256_from_hex_string("79be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798")
}

pub fn secp256k1_gy() -> U256 {
    u256_from_hex_string("483ada7726a3c4655da4fbfc0e1108a8fd17b448a68554199c47d08ffb10d4b8")
}
