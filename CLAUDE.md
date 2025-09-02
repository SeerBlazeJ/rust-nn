# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Development Commands

**Note**: Cargo is not available in the current environment. Use external Rust development tools or install Rust toolchain.

- `cargo run` - Run the neural network training simulation
- `cargo check` - Check code compilation without building
- `cargo build` - Build the project
- `cargo test` - Run tests (if any are added)

## Architecture Overview

This is a **from-scratch neural network implementation in pure Rust** without external ML libraries. The architecture follows a modular design with **extensive parallel processing** using Rust's `rayon` crate for multi-core performance:

### Core Components

- **Matrix (`src/matrix.rs`)**: Custom matrix implementation with **parallel operations** using rayon. All operations (multiply, add, subtract, transpose, ReLU activation, MSE loss, gradients) use `par_iter()` for multi-core processing. Uses `Vec<Vec<f32>>` internally with dimensions `d1` (rows) and `d0` (columns).

- **Neuron (`src/neurons.rs`)**: Individual neuron with weights, biases, and connections. Uses `Arc<Mutex<>>` for thread-safe shared ownership. Implements parallel forward evaluation with cycle detection and parallel backpropagation with gradient updates.

- **NetworkLayer (`src/layer.rs`)**: Collection of neurons forming a layer. Forward pass evaluates neurons in parallel and averages outputs, backward pass processes gradients in parallel across neurons.

- **Training Loop (`src/main.rs`)**: Builds feedforward network (input → 6 hidden layers → output), trains to learn `y = 2x` function using parallel mini-batch processing, MSE loss and gradient descent.

### Key Design Patterns

- **Thread-Safe Shared Ownership**: Neurons use `Arc<Mutex<>>` for bidirectional connections between layers, enabling parallel processing
- **Parallel Matrix Operations**: All matrix operations use rayon's parallel iterators for multi-core performance
- **Global Cycle Detection**: Thread-safe global visited set prevents infinite loops during forward propagation
- **Parallel Layer Processing**: Neurons within layers are evaluated and updated in parallel
- **Mini-Batch Training**: Multiple training samples processed concurrently with averaged gradients

### Dependencies

- `rand = "0.9.2"` - Random number generation for weight initialization
- `rayon = "1.11.0"` - Parallel processing for matrix operations and neural network computation
- `once_cell = "*"` - Thread-safe lazy statics for global cycle detection

### Current Training Task

The network learns to approximate `f(x) = 2x` using:
- Input: Random 32x32 matrices
- Target: Input scaled by 2.0
- Loss: Mean Squared Error
- Learning rate: 0.01 (scaled by batch size)
- Epochs: 6
- Batch size: 4 (parallel mini-batch processing)

### Matrix Dimensions

- `d1`: Number of rows (kept consistent at 32 for current implementation)
- `d0`: Number of columns (kept consistent at 32 for current implementation)
- All matrices are square (32x32) to simplify multiplication operations

## Testing and Verification

The implementation includes comprehensive testing modules:

- **`src/benchmark.rs`**: Performance benchmarks for matrix operations, network training, and thread safety
- **`src/test_correctness.rs`**: Mathematical correctness verification and parallel consistency tests
- **Main training loop**: Detailed timing breakdown per epoch (data generation, forward pass, backward pass)

Run `cargo run` to execute all tests and see performance metrics including:
- Matrix operation timings across different sizes
- Training epoch breakdown with parallel batch processing
- Thread safety validation with concurrent operations
- Mathematical correctness verification

## Threading Implementation Details

### Parallel Matrix Operations
- **Matrix multiplication**: Rows processed in parallel using `(0..self.d1).into_par_iter()`
- **Element-wise operations**: Each row processed concurrently with `par_iter().map()`
- **ReLU activation**: Applied in parallel across all matrix elements
- **Loss computation**: MSE loss calculated using parallel reduction

### Thread-Safe Neural Network
- **Neuron storage**: `Arc<Mutex<Neuron>>` instead of `Rc<RefCell<Neuron>>` for thread safety
- **Global cycle detection**: Thread-safe `Lazy<Arc<Mutex<HashSet<usize>>>>` for preventing infinite loops
- **Parallel neuron evaluation**: Neurons within layers process inputs concurrently
- **Parallel weight updates**: Gradient computation and weight updates use parallel iterators

### Mini-Batch Training
- **Batch generation**: Training samples created in parallel using `par_iter()`
- **Concurrent forward passes**: Multiple samples processed simultaneously
- **Gradient averaging**: Learning rate scaled by batch size for proper convergence
- **Batch size**: Currently set to 4 for optimal memory/performance balance