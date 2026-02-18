use tfhe::integer::U256;
use tfhe_ecdsa_rs::constants::*;

pub fn p_minus_1() -> U256 {
    u256_from_hex_string("fffffffffffffffffffffffffffffffffffffffffffffffffffffffefffffc2e")
}

pub fn p_minus_2() -> U256 {
    u256_from_hex_string("fffffffffffffffffffffffffffffffffffffffffffffffffffffffefffffc2d")
}
pub fn p_minus_3() -> U256 {
    u256_from_hex_string("fffffffffffffffffffffffffffffffffffffffffffffffffffffffefffffc2c")
}
