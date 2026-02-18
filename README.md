# TFHE ECDSA Advanced

This project implements ECDSA operations using Fully Homomorphic Encryption (FHE) with `tfhe-rs`. It focuses on high-performance modular arithmetic and elliptic curve operations over encrypted data.

## Design Principles & Optimizations

### 1. Karatsuba Multiplication
To optimize the multiplication of large encrypted integers (256-bit), we employ the Karatsuba algorithm. This reduces the number of expensive underlying FHE multiplications required compared to standard grade-school multiplication, significantly improving performance for large bit-widths.

### 2. Mersenne-like Modular Reduction
We leverage the special structure of the secp256k1 modulus ($P = 2^{256} - 2^{32} - 977$). By using a Mersenne-like reduction strategy, we can replace expensive general-purpose modular reduction (which requires division) with a series of efficient shifts, additions, and subtractions. This is crucial for performance in the FHE setting where division is extremely costly.

### 4. Multi-GPU Parallelism
The system is designed to fully utilize available hardware resources. It automatically detects all available GPUs on the system and distributes the workload across them. This parallel execution is essential for achieving practical performance with FHE operations.

## Getting Started

### Prerequisites

Ensure you have Rust and Cargo installed. If not, install them using rustup:

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

### Running Tests

This project supports both CPU and GPU execution.

#### 1. Plaintext Tests (Fast)
To verify the correctness of the underlying logic without FHE overhead:

```bash
cargo test --release --test plaintext_tests
```

#### 2. Ciphertext (FHE) Tests (Slow)
To run the full FHE ECDSA operations. **Note**: These tests are computationally intensive.

**Using GPU acceleration (Default):**
By default, the `gpu` feature is enabled. The code will automatically detect the number of available GPUs and utilize all of them for maximum performance.

Ensure you have a CUDA-capable GPU and appropriate drivers installed.

```bash
cargo test --release --test fhe_tests
```

> **Performance Note**: On a machine with **8x NVIDIA RTX 4090** GPUs, the full ciphertext test suite takes approximately **1300 seconds** to complete.

**Using CPU only (Very Slow):**
If no GPU is available, you must disable the default features:

```bash
cargo test --release --test fhe_tests --no-default-features
```
