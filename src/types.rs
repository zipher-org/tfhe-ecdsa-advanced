//! Core data types for FHE ECDSA operations.

use tfhe::integer::prelude::*;

use tfhe::integer::{
    BooleanBlock, IntegerCiphertext, RadixCiphertext, RadixClientKey, ServerKey, U256,
};

#[cfg(feature = "gpu")]
use tfhe::core_crypto::gpu::vec::GpuIndex;
#[cfg(feature = "gpu")]
use tfhe::core_crypto::gpu::CudaStreams;
#[cfg(feature = "gpu")]
use tfhe::integer::gpu::ciphertext::boolean_value::CudaBooleanBlock;
#[cfg(feature = "gpu")]
use tfhe::integer::gpu::ciphertext::{CudaIntegerRadixCiphertext, CudaUnsignedRadixCiphertext};
#[cfg(feature = "gpu")]
use tfhe::integer::gpu::server_key::CudaServerKey;
#[cfg(feature = "gpu")]
use tfhe::integer::CompressedServerKey;

use crate::constants::NUM_BLOCKS_256;
use crate::stats::Stats;

/// Unified ciphertext type for CPU and GPU.
pub enum InternalCiphertext {
    Cpu(RadixCiphertext),
    #[cfg(feature = "gpu")]
    Cuda(CudaUnsignedRadixCiphertext),
}

impl InternalCiphertext {
    pub fn duplicate(&self, key: &InternalServerKey) -> Self {
        match (self, key) {
            (InternalCiphertext::Cpu(c), _) => InternalCiphertext::Cpu(c.clone()),
            #[cfg(feature = "gpu")]
            (InternalCiphertext::Cuda(c), InternalServerKey::Cuda { streams, .. }) => {
                InternalCiphertext::Cuda(c.duplicate(streams))
            }
            #[cfg(feature = "gpu")]
            (InternalCiphertext::Cuda(_), _) => {
                panic!("Cannot duplicate CUDA ciphertext without CUDA context")
            }
            #[allow(unreachable_patterns)]
            _ => panic!("Invalid state for duplication"),
        }
    }
}

/// Unified boolean block type for CPU and GPU.
pub enum InternalBooleanBlock {
    Cpu(BooleanBlock),
    #[cfg(feature = "gpu")]
    Cuda(CudaBooleanBlock),
}

impl InternalBooleanBlock {
    pub fn duplicate(&self, key: &InternalServerKey) -> Self {
        match (self, key) {
            (InternalBooleanBlock::Cpu(b), _) => InternalBooleanBlock::Cpu(b.clone()),
            #[cfg(feature = "gpu")]
            (InternalBooleanBlock::Cuda(b), InternalServerKey::Cuda { streams, .. }) => {
                InternalBooleanBlock::Cuda(b.duplicate(streams))
            }
            #[cfg(feature = "gpu")]
            (InternalBooleanBlock::Cuda(_), _) => {
                panic!("Cannot duplicate CUDA boolean block without CUDA context")
            }
            #[allow(unreachable_patterns)]
            _ => panic!("Invalid state for duplication"),
        }
    }
}

/// Unified server key type for CPU and GPU.
pub enum InternalServerKey {
    Cpu(ServerKey),
    #[cfg(feature = "gpu")]
    Cuda {
        key: CudaServerKey,
        streams: CudaStreams,
    },
}

impl InternalServerKey {
    pub fn new_cpu(key: ServerKey) -> Self {
        Self::Cpu(key)
    }

    #[cfg(feature = "gpu")]
    pub fn new_cuda(key: CudaServerKey, streams: CudaStreams) -> Self {
        Self::Cuda { key, streams }
    }

    pub fn ensure_cuda(&self, ct: &mut InternalCiphertext) {
        match ct {
            InternalCiphertext::Cpu(c) => match self {
                #[cfg(feature = "gpu")]
                InternalServerKey::Cuda { streams, .. } => {
                    let cuda_ct = CudaUnsignedRadixCiphertext::from_radix_ciphertext(c, streams);
                    *ct = InternalCiphertext::Cuda(cuda_ct);
                }
                _ => {}
            },
            #[cfg(feature = "gpu")]
            InternalCiphertext::Cuda(_) => {}
            #[cfg(not(feature = "gpu"))]
            _ => {}
        }
    }

    fn ensure_cpu(&self, ct: &mut InternalCiphertext) {
        match ct {
            #[cfg(feature = "gpu")]
            InternalCiphertext::Cuda(c) => match self {
                InternalServerKey::Cuda { streams, .. } => {
                    let cpu_ct = c.to_radix_ciphertext(streams);
                    *ct = InternalCiphertext::Cpu(cpu_ct);
                }
                _ => panic!("Cannot convert CUDA ciphertext to CPU without streams"),
            },
            InternalCiphertext::Cpu(_) => {}
        }
    }

    fn ensure_boolean_cuda(&self, ct: &mut InternalBooleanBlock) {
        match ct {
            InternalBooleanBlock::Cpu(c) => match self {
                #[cfg(feature = "gpu")]
                InternalServerKey::Cuda { streams, .. } => {
                    let cuda_ct = CudaBooleanBlock::from_boolean_block(c, streams);
                    *ct = InternalBooleanBlock::Cuda(cuda_ct);
                }
                _ => {}
            },
            #[cfg(feature = "gpu")]
            InternalBooleanBlock::Cuda(_) => {}
            #[cfg(not(feature = "gpu"))]
            _ => {}
        }
    }

    fn ensure_boolean_cpu(&self, ct: &mut InternalBooleanBlock) {
        match ct {
            #[cfg(feature = "gpu")]
            InternalBooleanBlock::Cuda(c) => match self {
                InternalServerKey::Cuda { streams, .. } => {
                    let cpu_ct = c.to_boolean_block(streams);
                    *ct = InternalBooleanBlock::Cpu(cpu_ct);
                }
                _ => panic!("Cannot convert CUDA boolean block to CPU without streams"),
            },
            InternalBooleanBlock::Cpu(_) => {}
        }
    }

    pub fn extend_radix_with_trivial_zero_blocks_msb_assign(
        &self,
        ct: &mut InternalCiphertext,
        num_blocks: usize,
    ) {
        match self {
            InternalServerKey::Cpu(sk) => {
                self.ensure_cpu(ct);
                if let InternalCiphertext::Cpu(c) = ct {
                    sk.extend_radix_with_trivial_zero_blocks_msb_assign(c, num_blocks);
                }
            }
            #[cfg(feature = "gpu")]
            InternalServerKey::Cuda { key, streams } => {
                self.ensure_cuda(ct);
                if let InternalCiphertext::Cuda(c) = ct {
                    let extended =
                        key.extend_radix_with_trivial_zero_blocks_msb(c, num_blocks, streams);
                    *c = extended;
                }
            }
        }
    }

    pub fn trim_radix_blocks_msb(&self, ct: &mut InternalCiphertext, num_blocks: usize) {
        match self {
            InternalServerKey::Cpu(sk) => {
                self.ensure_cpu(ct);
                if let InternalCiphertext::Cpu(c) = ct {
                    sk.trim_radix_blocks_msb_assign(c, num_blocks);
                }
            }
            #[cfg(feature = "gpu")]
            InternalServerKey::Cuda { key, streams } => {
                self.ensure_cuda(ct);
                if let InternalCiphertext::Cuda(c) = ct {
                    let trimmed = key.trim_radix_blocks_msb(c, num_blocks, streams);
                    *c = trimmed;
                }
            }
        }
    }

    pub fn add_assign_parallelized(
        &self,
        ct_left: &mut InternalCiphertext,
        ct_right: &InternalCiphertext,
    ) {
        match self {
            InternalServerKey::Cpu(sk) => {
                self.ensure_cpu(ct_left);
                match ct_right {
                    InternalCiphertext::Cpu(r) => {
                        if let InternalCiphertext::Cpu(l) = ct_left {
                            sk.add_assign_parallelized(l, r);
                        }
                    }
                    #[cfg(feature = "gpu")]
                    InternalCiphertext::Cuda(_) => {
                        panic!("Cannot use CUDA ciphertext with CPU server key");
                    }
                }
            }
            #[cfg(feature = "gpu")]
            InternalServerKey::Cuda { key, streams } => {
                self.ensure_cuda(ct_left);

                if let InternalCiphertext::Cuda(l) = ct_left {
                    match ct_right {
                        InternalCiphertext::Cuda(r) => key.add_assign(l, r, streams),
                        InternalCiphertext::Cpu(r_cpu) => {
                            let r_cuda =
                                CudaUnsignedRadixCiphertext::from_radix_ciphertext(r_cpu, streams);
                            key.add_assign(l, &r_cuda, streams);
                        }
                    }
                }
            }
        }
    }

    pub fn scalar_sub_parallelized(
        &self,
        ct: &InternalCiphertext,
        scalar: U256,
    ) -> InternalCiphertext {
        match self {
            InternalServerKey::Cpu(sk) => match ct {
                InternalCiphertext::Cpu(c) => {
                    InternalCiphertext::Cpu(sk.scalar_sub_parallelized(c, scalar))
                }
                #[cfg(feature = "gpu")]
                InternalCiphertext::Cuda(_) => {
                    panic!("Cannot use CUDA ciphertext with CPU server key");
                }
            },
            #[cfg(feature = "gpu")]
            InternalServerKey::Cuda { key, streams } => match ct {
                InternalCiphertext::Cuda(c) => {
                    let res = key.scalar_sub(c, scalar, streams);
                    InternalCiphertext::Cuda(res)
                }
                InternalCiphertext::Cpu(c) => {
                    let c_cuda = CudaUnsignedRadixCiphertext::from_radix_ciphertext(c, streams);
                    let res = key.scalar_sub(&c_cuda, scalar, streams);
                    InternalCiphertext::Cuda(res)
                }
            },
        }
    }

    pub fn scalar_ge_parallelized(
        &self,
        ct: &InternalCiphertext,
        scalar: U256,
    ) -> InternalBooleanBlock {
        match self {
            InternalServerKey::Cpu(sk) => match ct {
                InternalCiphertext::Cpu(c) => {
                    InternalBooleanBlock::Cpu(sk.scalar_ge_parallelized(c, scalar))
                }
                #[cfg(feature = "gpu")]
                InternalCiphertext::Cuda(_) => {
                    panic!("Cannot use CUDA ciphertext with CPU server key");
                }
            },
            #[cfg(feature = "gpu")]
            InternalServerKey::Cuda { key, streams } => {
                let cuda_res = match ct {
                    InternalCiphertext::Cuda(c) => key.scalar_ge(c, scalar, streams),
                    InternalCiphertext::Cpu(c) => {
                        let c_cuda = CudaUnsignedRadixCiphertext::from_radix_ciphertext(c, streams);
                        key.scalar_ge(&c_cuda, scalar, streams)
                    }
                };
                InternalBooleanBlock::Cuda(cuda_res)
            }
        }
    }

    pub fn if_then_else_parallelized(
        &self,
        condition: &InternalBooleanBlock,
        true_ct: &InternalCiphertext,
        false_ct: &InternalCiphertext,
    ) -> InternalCiphertext {
        match self {
            InternalServerKey::Cpu(sk) => {
                let t_cpu = match true_ct {
                    InternalCiphertext::Cpu(c) => c.clone(),
                    #[cfg(feature = "gpu")]
                    InternalCiphertext::Cuda(_) => {
                        panic!("Cannot use CUDA ciphertext with CPU server key")
                    }
                };
                let f_cpu = match false_ct {
                    InternalCiphertext::Cpu(c) => c.clone(),
                    #[cfg(feature = "gpu")]
                    InternalCiphertext::Cuda(_) => {
                        panic!("Cannot use CUDA ciphertext with CPU server key")
                    }
                };
                let cond_cpu = match condition {
                    InternalBooleanBlock::Cpu(c) => c,
                    #[cfg(feature = "gpu")]
                    InternalBooleanBlock::Cuda(_) => {
                        panic!("Cannot use CUDA condition with CPU server key")
                    }
                };
                InternalCiphertext::Cpu(sk.if_then_else_parallelized(cond_cpu, &t_cpu, &f_cpu))
            }
            #[cfg(feature = "gpu")]
            InternalServerKey::Cuda { key, streams } => {
                let cond_cuda_owned;
                let cond_cuda = match condition {
                    InternalBooleanBlock::Cuda(c) => c,
                    InternalBooleanBlock::Cpu(c) => {
                        cond_cuda_owned = CudaBooleanBlock::from_boolean_block(c, streams);
                        &cond_cuda_owned
                    }
                };

                let t_cuda_owned;
                let t_ref = match true_ct {
                    InternalCiphertext::Cuda(c) => c,
                    InternalCiphertext::Cpu(c) => {
                        t_cuda_owned =
                            CudaUnsignedRadixCiphertext::from_radix_ciphertext(c, streams);
                        &t_cuda_owned
                    }
                };

                let f_cuda_owned;
                let f_ref = match false_ct {
                    InternalCiphertext::Cuda(c) => c,
                    InternalCiphertext::Cpu(c) => {
                        f_cuda_owned =
                            CudaUnsignedRadixCiphertext::from_radix_ciphertext(c, streams);
                        &f_cuda_owned
                    }
                };

                let res = key.if_then_else(cond_cuda, t_ref, f_ref, streams);
                InternalCiphertext::Cuda(res)
            }
        }
    }

    pub fn create_trivial_radix(&self, check: U256, num_blocks: usize) -> InternalCiphertext {
        match self {
            InternalServerKey::Cpu(sk) => {
                InternalCiphertext::Cpu(sk.create_trivial_radix(check, num_blocks))
            }
            #[cfg(feature = "gpu")]
            InternalServerKey::Cuda { key, streams } => {
                InternalCiphertext::Cuda(key.create_trivial_radix(check, num_blocks, streams))
            }
        }
    }

    pub fn mul_parallelized(
        &self,
        ct_left: &InternalCiphertext,
        ct_right: &InternalCiphertext,
    ) -> InternalCiphertext {
        match self {
            InternalServerKey::Cpu(sk) => {
                let l_cpu = match ct_left {
                    InternalCiphertext::Cpu(c) => c,
                    #[cfg(feature = "gpu")]
                    InternalCiphertext::Cuda(_) => panic!("Mismatch types in mul"),
                };
                let r_cpu = match ct_right {
                    InternalCiphertext::Cpu(c) => c,
                    #[cfg(feature = "gpu")]
                    InternalCiphertext::Cuda(_) => panic!("Mismatch types in mul"),
                };
                InternalCiphertext::Cpu(sk.mul_parallelized(l_cpu, r_cpu))
            }
            #[cfg(feature = "gpu")]
            InternalServerKey::Cuda { key, streams } => {
                let l_cuda = match ct_left {
                    InternalCiphertext::Cuda(c) => c,
                    InternalCiphertext::Cpu(_) => panic!("Mismatch types in mul"),
                };
                let r_cuda = match ct_right {
                    InternalCiphertext::Cuda(c) => c,
                    InternalCiphertext::Cpu(_) => panic!("Mismatch types in mul"),
                };
                InternalCiphertext::Cuda(key.mul(l_cuda, r_cuda, streams))
            }
        }
    }

    pub fn sub_assign_parallelized(
        &self,
        ct_left: &mut InternalCiphertext,
        ct_right: &InternalCiphertext,
    ) {
        match self {
            InternalServerKey::Cpu(sk) => {
                self.ensure_cpu(ct_left);
                if let InternalCiphertext::Cpu(l) = ct_left {
                    match ct_right {
                        InternalCiphertext::Cpu(r) => sk.sub_assign_parallelized(l, r),
                        #[cfg(feature = "gpu")]
                        InternalCiphertext::Cuda(_) => {
                            panic!("Cannot use CUDA ciphertext with CPU server key");
                        }
                    }
                }
            }
            #[cfg(feature = "gpu")]
            InternalServerKey::Cuda { key, streams } => {
                self.ensure_cuda(ct_left);
                if let InternalCiphertext::Cuda(l) = ct_left {
                    match ct_right {
                        InternalCiphertext::Cuda(r) => key.sub_assign(l, r, streams),
                        InternalCiphertext::Cpu(r_cpu) => {
                            let r_cuda =
                                CudaUnsignedRadixCiphertext::from_radix_ciphertext(r_cpu, streams);
                            key.sub_assign(l, &r_cuda, streams);
                        }
                    }
                }
            }
        }
    }

    pub fn scalar_mul_assign_parallelized(&self, ct: &mut InternalCiphertext, scalar: U256) {
        match self {
            InternalServerKey::Cpu(sk) => {
                self.ensure_cpu(ct);
                if let InternalCiphertext::Cpu(l) = ct {
                    sk.scalar_mul_assign_parallelized(l, scalar);
                }
            }
            #[cfg(feature = "gpu")]
            InternalServerKey::Cuda { key, streams } => {
                self.ensure_cuda(ct);
                if let InternalCiphertext::Cuda(l) = ct {
                    key.scalar_mul_assign(l, scalar, streams);
                }
            }
        }
    }

    pub fn scalar_add_parallelized(
        &self,
        ct: &InternalCiphertext,
        scalar: U256,
    ) -> InternalCiphertext {
        match self {
            InternalServerKey::Cpu(sk) => match ct {
                InternalCiphertext::Cpu(c) => {
                    InternalCiphertext::Cpu(sk.scalar_add_parallelized(c, scalar))
                }
                #[cfg(feature = "gpu")]
                InternalCiphertext::Cuda(_) => {
                    panic!("Cannot use CUDA ciphertext with CPU server key");
                }
            },
            #[cfg(feature = "gpu")]
            InternalServerKey::Cuda { key, streams } => match ct {
                InternalCiphertext::Cuda(c) => {
                    InternalCiphertext::Cuda(key.scalar_add(c, scalar, streams))
                }
                InternalCiphertext::Cpu(c) => {
                    let c_cuda = CudaUnsignedRadixCiphertext::from_radix_ciphertext(c, streams);
                    InternalCiphertext::Cuda(key.scalar_add(&c_cuda, scalar, streams))
                }
            },
        }
    }

    pub fn scalar_right_shift_assign_parallelized(
        &self,
        ct: &mut InternalCiphertext,
        shift: usize,
    ) {
        match self {
            InternalServerKey::Cpu(sk) => {
                self.ensure_cpu(ct);
                if let InternalCiphertext::Cpu(c) = ct {
                    sk.scalar_right_shift_assign_parallelized(c, shift);
                }
            }
            #[cfg(feature = "gpu")]
            InternalServerKey::Cuda { key, streams } => {
                self.ensure_cuda(ct);
                if let InternalCiphertext::Cuda(c) = ct {
                    key.scalar_right_shift_assign(c, shift as u64, streams);
                }
            }
        }
    }

    pub fn scalar_left_shift_assign_parallelized(&self, ct: &mut InternalCiphertext, shift: usize) {
        match self {
            InternalServerKey::Cpu(sk) => {
                self.ensure_cpu(ct);
                if let InternalCiphertext::Cpu(c) = ct {
                    sk.scalar_left_shift_assign_parallelized(c, shift);
                }
            }
            #[cfg(feature = "gpu")]
            InternalServerKey::Cuda { key, streams } => {
                self.ensure_cuda(ct);
                if let InternalCiphertext::Cuda(c) = ct {
                    key.scalar_left_shift_assign(c, shift as u64, streams);
                }
            }
        }
    }

    // Boolean ops

    pub fn create_trivial_boolean_block(&self, val: bool) -> InternalBooleanBlock {
        match self {
            InternalServerKey::Cpu(sk) => {
                InternalBooleanBlock::Cpu(sk.create_trivial_boolean_block(val))
            }
            #[cfg(feature = "gpu")]
            InternalServerKey::Cuda { key, streams } => {
                let radix = key.create_trivial_radix(if val { 1u64 } else { 0u64 }, 1, streams);
                InternalBooleanBlock::Cuda(CudaBooleanBlock(radix))
            }
        }
    }

    pub fn boolean_bitor_assign(
        &self,
        ct_left: &mut InternalBooleanBlock,
        ct_right: &InternalBooleanBlock,
    ) {
        match self {
            InternalServerKey::Cpu(sk) => {
                self.ensure_boolean_cpu(ct_left);
                if let InternalBooleanBlock::Cpu(l) = ct_left {
                    match ct_right {
                        InternalBooleanBlock::Cpu(r) => sk.boolean_bitor_assign(l, r),
                        #[cfg(feature = "gpu")]
                        InternalBooleanBlock::Cuda(_) => {
                            panic!("Cannot use CUDA boolean block with CPU server key")
                        }
                    }
                }
            }
            #[cfg(feature = "gpu")]
            InternalServerKey::Cuda { key, streams } => {
                self.ensure_boolean_cuda(ct_left);
                if let InternalBooleanBlock::Cuda(l) = ct_left {
                    match ct_right {
                        InternalBooleanBlock::Cuda(r) => key.boolean_bitor_assign(l, r, streams),
                        InternalBooleanBlock::Cpu(r_cpu) => {
                            let r_cuda = CudaBooleanBlock::from_boolean_block(r_cpu, streams);
                            key.boolean_bitor_assign(l, &r_cuda, streams);
                        }
                    }
                }
            }
        }
    }

    pub fn boolean_bitand(
        &self,
        ct_left: &InternalBooleanBlock,
        ct_right: &InternalBooleanBlock,
    ) -> InternalBooleanBlock {
        match self {
            InternalServerKey::Cpu(sk) => {
                let l_cpu = match ct_left {
                    InternalBooleanBlock::Cpu(b) => b,
                    #[cfg(feature = "gpu")]
                    InternalBooleanBlock::Cuda(_) => {
                        panic!("Cannot use CUDA boolean block with CPU server key")
                    }
                };
                let r_cpu = match ct_right {
                    InternalBooleanBlock::Cpu(b) => b,
                    #[cfg(feature = "gpu")]
                    InternalBooleanBlock::Cuda(_) => {
                        panic!("Cannot use CUDA boolean block with CPU server key")
                    }
                };
                InternalBooleanBlock::Cpu(sk.boolean_bitand(l_cpu, r_cpu))
            }
            #[cfg(feature = "gpu")]
            InternalServerKey::Cuda { key, streams } => {
                let l_cuda_owned;
                let l_ref = match ct_left {
                    InternalBooleanBlock::Cuda(c) => c,
                    InternalBooleanBlock::Cpu(c) => {
                        l_cuda_owned = CudaBooleanBlock::from_boolean_block(c, streams);
                        &l_cuda_owned
                    }
                };

                let r_cuda_owned;
                let r_ref = match ct_right {
                    InternalBooleanBlock::Cuda(c) => c,
                    InternalBooleanBlock::Cpu(c) => {
                        r_cuda_owned = CudaBooleanBlock::from_boolean_block(c, streams);
                        &r_cuda_owned
                    }
                };

                let res = key.boolean_bitand(l_ref, r_ref, streams);
                InternalBooleanBlock::Cuda(res)
            }
        }
    }

    pub fn boolean_bitnot(&self, ct: &InternalBooleanBlock) -> InternalBooleanBlock {
        match self {
            InternalServerKey::Cpu(sk) => {
                let c_cpu = match ct {
                    InternalBooleanBlock::Cpu(b) => b,
                    #[cfg(feature = "gpu")]
                    InternalBooleanBlock::Cuda(_) => {
                        panic!("Cannot use CUDA boolean block with CPU server key")
                    }
                };
                InternalBooleanBlock::Cpu(sk.boolean_bitnot(c_cpu))
            }
            #[cfg(feature = "gpu")]
            InternalServerKey::Cuda { key, streams } => {
                let c_cuda_owned;
                let c_ref = match ct {
                    InternalBooleanBlock::Cuda(c) => c,
                    InternalBooleanBlock::Cpu(c) => {
                        c_cuda_owned = CudaBooleanBlock::from_boolean_block(c, streams);
                        &c_cuda_owned
                    }
                };
                let res = key.boolean_bitnot(c_ref, streams);
                InternalBooleanBlock::Cuda(res)
            }
        }
    }
}

/// A 256-bit unsigned integer encrypted as a single TFHE RadixCiphertext.
///
/// It uses 256 blocks of 1 bit each (assuming PARAM_MESSAGE_2_CARRY_2_KS_PBS).
pub struct EncUint256 {
    pub cipher: InternalCiphertext,
}

impl EncUint256 {
    pub fn duplicate(&self, ctx: &FheContext) -> Self {
        Self {
            cipher: self.cipher.duplicate(&ctx.server_key),
        }
    }
}

/// An elliptic curve point in Jacobian projective coordinates (X, Y, Z).
///
/// The affine coordinates are recovered as: x = X / Z^2, y = Y / Z^3.
pub struct JacobianPoint {
    pub x: EncUint256,
    pub y: EncUint256,
    pub z: EncUint256,
}

impl JacobianPoint {
    pub fn duplicate(&self, ctx: &FheContext) -> Self {
        Self {
            x: self.x.duplicate(ctx),
            y: self.y.duplicate(ctx),
            z: self.z.duplicate(ctx),
        }
    }
}

impl EncUint256 {
    /// Encrypts a plaintext `U256` value using the client key.
    pub fn encrypt(value: U256, client_key: &RadixClientKey) -> Self {
        let mut blocks = Vec::with_capacity(NUM_BLOCKS_256);
        // Extract low 128 bits: value & (2^128 - 1)
        let mask_128 = U256::from(u128::MAX);
        let low_u256 = value & mask_128;
        let low = u128::try_from(low_u256).unwrap();

        let high_u256 = value >> 128u32;
        let high = u128::try_from(high_u256).unwrap();

        let words = [
            low as u64,
            (low >> 64) as u64,
            high as u64,
            (high >> 64) as u64,
        ];

        for i in 0..4 {
            let part: RadixCiphertext = client_key.encrypt(words[i]);
            blocks.extend(part.blocks().to_vec());
        }

        Self {
            cipher: InternalCiphertext::Cpu(RadixCiphertext::from(blocks)),
        }
    }

    pub fn constant(value: U256, server_key: &InternalServerKey) -> Self {
        Self {
            cipher: server_key.create_trivial_radix(value, NUM_BLOCKS_256),
        }
    }

    /// Decrypts the ciphertext using the client key.
    pub fn decrypt(&self, client_key: &RadixClientKey) -> U256 {
        match &self.cipher {
            InternalCiphertext::Cpu(c) => client_key.decrypt(c),
            #[cfg(feature = "gpu")]
            InternalCiphertext::Cuda(_) => {
                panic!("Decrypting Cuda ciphertext requires moving to CPU with streams, which are not available here.");
            }
        }
    }

    /// Decrypts using the context (required for GPU ciphertexts to access streams).
    pub fn decrypt_using_context(&self, client_key: &RadixClientKey, ctx: &FheContext) -> U256 {
        match &self.cipher {
            InternalCiphertext::Cpu(c) => client_key.decrypt(c),
            #[cfg(feature = "gpu")]
            InternalCiphertext::Cuda(c) => match &ctx.server_key {
                InternalServerKey::Cuda { streams, .. } => {
                    let cpu_ct = c.to_radix_ciphertext(streams);
                    client_key.decrypt(&cpu_ct)
                }
                _ => panic!("Cuda ciphertext but context has Cpu key?"),
            },
        }
    }
}

/// FHE context holding the server key, precomputed table, and performance statistics.
///
/// Passed to all FHE operations to provide access to homomorphic keys,
/// optimized lookups, and record execution metrics.
pub struct FheContext {
    pub server_key: InternalServerKey,
    pub client_key: RadixClientKey,
    pub stats: Stats,
    pub precomputed_table: Vec<Vec<(EncUint256, EncUint256)>>,
    pub precomputed_window_indices: Vec<usize>,
    pub scalar_window_bits: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct FheContextConfig {
    pub build_precomputed_table: bool,
    pub max_precomputed_windows: Option<usize>,
    pub scalar_window_bits: usize,
}

impl Default for FheContextConfig {
    fn default() -> Self {
        Self {
            build_precomputed_table: true,
            max_precomputed_windows: None,
            scalar_window_bits: crate::plaintext::DEFAULT_SCALAR_WINDOW_BITS,
        }
    }
}

impl FheContext {
    fn encrypt_precomputed_windows(
        server_key: &InternalServerKey,
        client_key: &RadixClientKey,
        window_indices: &[usize],
        scalar_window_bits: usize,
    ) -> Vec<Vec<(EncUint256, EncUint256)>> {
        let plain_table =
            crate::plaintext::get_precomputed_table_with_window_bits(scalar_window_bits);
        let mut precomputed_table = Vec::with_capacity(window_indices.len());

        for &window_idx in window_indices {
            assert!(
                window_idx < plain_table.len(),
                "window index {window_idx} out of bounds {}",
                plain_table.len()
            );
            let window = &plain_table[window_idx];
            let mut encrypted_window = Vec::with_capacity(window.len());
            for (px, py) in window.iter() {
                let mut ex = EncUint256::encrypt(*px, client_key);
                let mut ey = EncUint256::encrypt(*py, client_key);

                server_key.ensure_cuda(&mut ex.cipher);
                server_key.ensure_cuda(&mut ey.cipher);
                encrypted_window.push((ex, ey));
            }
            precomputed_table.push(encrypted_window);
        }

        precomputed_table
    }

    fn new_with_window_indices(
        server_key: InternalServerKey,
        client_key: &RadixClientKey,
        config: FheContextConfig,
        window_indices: Vec<usize>,
    ) -> Self {
        let stats = Stats::default();
        let _timer = stats.time_scope("ctx_initialization");

        let (precomputed_table, precomputed_window_indices) = if config.build_precomputed_table {
            (
                Self::encrypt_precomputed_windows(
                    &server_key,
                    client_key,
                    &window_indices,
                    config.scalar_window_bits,
                ),
                window_indices,
            )
        } else {
            (Vec::new(), Vec::new())
        };

        drop(_timer);

        Self {
            server_key,
            client_key: client_key.clone(),
            stats,
            precomputed_table,
            precomputed_window_indices,
            scalar_window_bits: config.scalar_window_bits,
        }
    }

    pub fn new(server_key: InternalServerKey, client_key: &RadixClientKey) -> Self {
        Self::new_with_config(server_key, client_key, FheContextConfig::default())
    }

    pub fn new_without_precomputed_table(
        server_key: InternalServerKey,
        client_key: &RadixClientKey,
    ) -> Self {
        Self::new_with_config(
            server_key,
            client_key,
            FheContextConfig {
                build_precomputed_table: false,
                max_precomputed_windows: None,
                scalar_window_bits: crate::plaintext::DEFAULT_SCALAR_WINDOW_BITS,
            },
        )
    }

    pub fn new_with_config(
        server_key: InternalServerKey,
        client_key: &RadixClientKey,
        config: FheContextConfig,
    ) -> Self {
        crate::plaintext::ensure_supported_scalar_window_bits(config.scalar_window_bits);
        let all_windows =
            crate::plaintext::get_precomputed_table_with_window_bits(config.scalar_window_bits)
                .len();
        let total_windows = config
            .max_precomputed_windows
            .map(|w| w.min(all_windows))
            .unwrap_or(all_windows);
        let window_indices = (0..total_windows).collect::<Vec<_>>();
        Self::new_with_window_indices(server_key, client_key, config, window_indices)
    }

    #[cfg(feature = "gpu")]
    pub fn multi_gpu_contexts(
        client_key: &RadixClientKey,
        gpu_indexes: &[u32],
        config: FheContextConfig,
    ) -> Vec<Self> {
        assert!(!gpu_indexes.is_empty(), "gpu_indexes cannot be empty");

        let compressed = CompressedServerKey::new_radix_compressed_server_key(client_key.as_ref());
        crate::plaintext::ensure_supported_scalar_window_bits(config.scalar_window_bits);
        let all_windows =
            crate::plaintext::get_precomputed_table_with_window_bits(config.scalar_window_bits)
                .len();
        let total_windows = config
            .max_precomputed_windows
            .map(|w| w.min(all_windows))
            .unwrap_or(all_windows);
        let gpu_count = gpu_indexes.len();
        let jobs = gpu_indexes
            .iter()
            .enumerate()
            .map(|(worker_rank, &gpu_index)| {
                let window_indices = (0..total_windows)
                    .filter(|window_idx| window_idx % gpu_count == worker_rank)
                    .collect::<Vec<_>>();
                (gpu_index, window_indices)
            })
            .collect::<Vec<_>>();

        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(jobs.len());
            for (gpu_index, window_indices) in jobs.into_iter() {
                let compressed_local = compressed.clone();
                let client_key_local = client_key.clone();
                handles.push(scope.spawn(move || {
                    let streams = CudaStreams::new_single_gpu(GpuIndex::new(gpu_index));
                    let cuda_key = CudaServerKey::decompress_from_cpu(&compressed_local, &streams);
                    let server_key = InternalServerKey::new_cuda(cuda_key, streams);
                    FheContext::new_with_window_indices(
                        server_key,
                        &client_key_local,
                        config,
                        window_indices,
                    )
                }));
            }

            handles
                .into_iter()
                .map(|handle| {
                    handle
                        .join()
                        .expect("multi-GPU context init thread panicked")
                })
                .collect()
        })
    }

    pub fn encrypt_bool(&self, value: bool, client_key: &RadixClientKey) -> InternalBooleanBlock {
        let u_val = if value { 1u64 } else { 0u64 };
        let ct_radix = client_key.encrypt(u_val);
        let block = ct_radix.blocks()[0].clone();
        let bool_block = BooleanBlock::new_unchecked(block);

        match &self.server_key {
            InternalServerKey::Cpu(_) => InternalBooleanBlock::Cpu(bool_block),
            #[cfg(feature = "gpu")]
            InternalServerKey::Cuda { streams, .. } => {
                let cuda_block = CudaBooleanBlock::from_boolean_block(&bool_block, streams);
                InternalBooleanBlock::Cuda(cuda_block)
            }
        }
    }
}
