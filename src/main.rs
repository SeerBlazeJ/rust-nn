mod matrix;
use matrix::Matrix;

mod neurons;
use neurons::Neuron;

mod layer;
use layer::NetworkLayer;

mod benchmark;
use benchmark::{benchmark_matrix_operations, benchmark_network_training, test_thread_safety};

mod test_correctness;
use test_correctness::{test_matrix_correctness, test_parallel_consistency};

mod sequential_matrix;

mod comparison;
use comparison::run_performance_comparison;

use rayon::prelude::*;
use std::sync::{Arc, Mutex};
use std::time::Instant;

fn main() {
    // Run correctness tests first
    test_matrix_correctness();
    test_parallel_consistency();
    
    // Run performance comparison between parallel and sequential
    run_performance_comparison();
    
    // Run benchmarks to verify threading performance
    benchmark_matrix_operations();
    benchmark_network_training();
    test_thread_safety();
    
    println!("\n=== Main Training Loop ===");
    
    // Matrix dimensions (keep small for test)
    let d1 = 32;
    let d0 = 32;

    // Create input layer (e.g., 2 neurons)
    let input_layer = NetworkLayer::new(3, d1, d0);

    // Create 6 hidden layers (each with 3 neurons)
    let mut hidden_layers: Vec<NetworkLayer> = Vec::with_capacity(6);
    for _ in 0..6 {
        hidden_layers.push(NetworkLayer::new(3, d1, d0));
    }

    // Create output layer (e.g., 2 neurons)
    let output_layer = NetworkLayer::new(2, d1, d0);

    // --- Connect layers ---
    NetworkLayer::connect_next(&input_layer, &hidden_layers[0]);
    for i in 0..5 {
        NetworkLayer::connect_next(&hidden_layers[i], &hidden_layers[i + 1]);
    }
    NetworkLayer::connect_next(&hidden_layers[5], &output_layer);

    // Hyperparameters
    let learning_rate = 0.01f32;
    let epochs = 6;
    let batch_size = 4; // Process multiple samples in parallel

    // Training loop with parallel mini-batches and timing
    let total_start = Instant::now();
    
    for epoch in 0..epochs {
        let epoch_start = Instant::now();
        
        // Generate multiple training samples for parallel processing
        let data_gen_start = Instant::now();
        let training_data: Vec<(Matrix, Matrix)> = (0..batch_size)
            .into_par_iter()
            .map(|_| {
                let input_data = Matrix::random(d1, d0);
                let target = input_data.mul_scalar(2.0);
                (input_data, target)
            })
            .collect();
        let data_gen_time = data_gen_start.elapsed();

        // Process batch in parallel
        let forward_start = Instant::now();
        let batch_results: Vec<(Matrix, f32)> = training_data
            .par_iter()
            .map(|(input_data, target)| {
                // --- Forward pass ---
                let mut current_output = input_layer.forward(input_data);
                for hidden in &hidden_layers {
                    current_output = hidden.forward(&current_output);
                }
                let final_output = output_layer.forward(&current_output);

                // Calculate loss
                let loss = final_output.mse_loss(target);
                (final_output, loss)
            })
            .collect();
        let forward_time = forward_start.elapsed();

        // Average loss across batch
        let avg_loss = batch_results.iter().map(|(_, loss)| loss).sum::<f32>() / batch_size as f32;

        // Backward pass for each sample in the batch
        let backward_start = Instant::now();
        for (i, (input_data, target)) in training_data.iter().enumerate() {
            let final_output = &batch_results[i].0;
            
            // --- Backward pass ---
            let mut grad = final_output.mse_grad(target);
            grad = output_layer.backward(&grad, learning_rate / batch_size as f32); // Scale learning rate by batch size

            for hidden in hidden_layers.iter().rev() {
                grad = hidden.backward(&grad, learning_rate / batch_size as f32);
            }
            // Input layer backward if desired (comment out if input layer is fixed)
            //input_layer.backward(&grad, learning_rate / batch_size as f32);
        }
        let backward_time = backward_start.elapsed();
        
        let epoch_time = epoch_start.elapsed();
        
        println!("Epoch {} - Loss: {:.4} | Total: {:.1}ms (Data: {:.1}ms, Forward: {:.1}ms, Backward: {:.1}ms)", 
                epoch + 1, avg_loss,
                epoch_time.as_secs_f64() * 1000.0,
                data_gen_time.as_secs_f64() * 1000.0,
                forward_time.as_secs_f64() * 1000.0,
                backward_time.as_secs_f64() * 1000.0);
    }
    
    let total_time = total_start.elapsed();
    println!("\nTotal training completed in: {:.2}ms", total_time.as_secs_f64() * 1000.0);
    println!("Average time per epoch: {:.2}ms", total_time.as_secs_f64() * 1000.0 / epochs as f64);
    
    // Save detailed training results to file
    save_training_results(epochs, total_time.as_secs_f64() * 1000.0);
}

fn save_training_results(epochs: i32, total_time_ms: f64) {
    use std::fs::File;
    use std::io::Write;
    
    let mut file = File::create("training_results.txt").expect("Could not create training results file");
    
    writeln!(file, "Neural Network Training Results - Parallel Implementation").unwrap();
    writeln!(file, "=".repeat(55)).unwrap();
    writeln!(file, "Configuration:").unwrap();
    writeln!(file, "  - Matrix dimensions: 32x32").unwrap();
    writeln!(file, "  - Network: 3 input → 6 hidden layers (3 neurons each) → 2 output").unwrap();
    writeln!(file, "  - Batch size: 4 (parallel processing)").unwrap();
    writeln!(file, "  - Learning rate: 0.01 (scaled by batch size)").unwrap();
    writeln!(file, "  - Epochs: {}", epochs).unwrap();
    writeln!(file, "\nPerformance Metrics:").unwrap();
    writeln!(file, "  - Total training time: {:.2}ms", total_time_ms).unwrap();
    writeln!(file, "  - Average time per epoch: {:.2}ms", total_time_ms / epochs as f64).unwrap();
    writeln!(file, "  - CPU cores utilized: {}", num_cpus::get()).unwrap();
    writeln!(file, "  - Rayon threads: {}", rayon::current_num_threads()).unwrap();
    writeln!(file, "\nThreading Implementation:").unwrap();
    writeln!(file, "  - Matrix operations: Parallel with rayon::par_iter()").unwrap();
    writeln!(file, "  - Neuron evaluation: Concurrent within layers").unwrap();
    writeln!(file, "  - Mini-batch processing: Parallel forward passes").unwrap();
    writeln!(file, "  - Memory safety: Arc<Mutex<>> for thread-safe shared ownership").unwrap();
    
    println!("\n✓ Training results saved to: training_results.txt");
}
