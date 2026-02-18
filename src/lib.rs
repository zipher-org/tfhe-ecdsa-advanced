//! FHE ECDSA library: homomorphic encryption of ECDSA public key computation on secp256k1.
//!
//! # Module Structure
//!
//! - [`constants`]: secp256k1 curve parameters (P, MU, G) and limb configuration.
//! - [`types`]: Core data types (`EncUint256`, `JacobianPoint`).
//! - [`fhe_ops`]: FHE-encrypted modular arithmetic and point operations.
//! - [`plaintext`]: Plaintext reference implementations for testing.
//! - [`stats`]: Performance statistics for FHE operations.

pub mod constants;
pub mod fhe_ops;
pub mod plaintext;
pub mod stats;
pub mod types;

pub use constants::*;
pub use fhe_ops::*;
pub use types::*;
