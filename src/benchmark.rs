use crate::matrix::Matrix;
use std::time::Instant;

pub fn benchmark_matrix_operations() {
    println!("=== Matrix Operations Benchmark ===");
    
    // Test different matrix sizes
    let sizes = vec![16, 32, 64, 128];
    
    for &size in &sizes {
        println!("\nMatrix size: {}x{}", size, size);
        
        let a = Matrix::random(size, size);
        let b = Matrix::random(size, size);
        
        // Matrix multiplication benchmark
        let start = Instant::now();
        let _result = &a * &b;
        let duration = start.elapsed();
        println!("  Matrix multiplication: {:.2}ms", duration.as_secs_f64() * 1000.0);
        
        // ReLU activation benchmark
        let start = Instant::now();
        let _result = a.relu();
        let duration = start.elapsed();
        println!("  ReLU activation: {:.2}ms", duration.as_secs_f64() * 1000.0);
        
        // MSE loss benchmark
        let start = Instant::now();
        let _loss = a.mse_loss(&b);
        let duration = start.elapsed();
        println!("  MSE loss: {:.2}ms", duration.as_secs_f64() * 1000.0);
        
        // Addition benchmark
        let start = Instant::now();
        let _result = &a + &b;
        let duration = start.elapsed();
        println!("  Matrix addition: {:.2}ms", duration.as_secs_f64() * 1000.0);
    }
}

pub fn benchmark_network_training() {
    println!("\n=== Network Training Benchmark ===");
    
    use crate::{NetworkLayer, Neuron};
    
    let d1 = 64;
    let d0 = 64;
    
    // Create a smaller network for benchmarking
    let input_layer = NetworkLayer::new(2, d1, d0);
    let hidden_layer = NetworkLayer::new(3, d1, d0);
    let output_layer = NetworkLayer::new(1, d1, d0);
    
    NetworkLayer::connect_next(&input_layer, &hidden_layer);
    NetworkLayer::connect_next(&hidden_layer, &output_layer);
    
    let learning_rate = 0.01f32;
    let test_epochs = 3;
    
    let start = Instant::now();
    
    for epoch in 0..test_epochs {
        let input_data = Matrix::random(d1, d0);
        let target = input_data.mul_scalar(2.0);
        
        // Forward pass
        let epoch_start = Instant::now();
        let mut current_output = input_layer.forward(&input_data);
        current_output = hidden_layer.forward(&current_output);
        let final_output = output_layer.forward(&current_output);
        let forward_time = epoch_start.elapsed();
        
        // Loss calculation
        let loss = final_output.mse_loss(&target);
        
        // Backward pass
        let backward_start = Instant::now();
        let mut grad = final_output.mse_grad(&target);
        grad = output_layer.backward(&grad, learning_rate);
        grad = hidden_layer.backward(&grad, learning_rate);
        let backward_time = backward_start.elapsed();
        
        println!("Epoch {} - Loss: {:.4}, Forward: {:.2}ms, Backward: {:.2}ms", 
                epoch + 1, loss, 
                forward_time.as_secs_f64() * 1000.0,
                backward_time.as_secs_f64() * 1000.0);
    }
    
    let total_time = start.elapsed();
    println!("Total training time: {:.2}ms", total_time.as_secs_f64() * 1000.0);
}

pub fn test_thread_safety() {
    println!("\n=== Thread Safety Test ===");
    
    use std::sync::Arc;
    use std::thread;
    
    let matrix = Arc::new(Matrix::random(32, 32));
    let num_threads = 4;
    
    let start = Instant::now();
    
    let handles: Vec<_> = (0..num_threads)
        .map(|i| {
            let matrix_clone = Arc::clone(&matrix);
            thread::spawn(move || {
                for _ in 0..10 {
                    let _result = matrix_clone.relu();
                    let _result = matrix_clone.mul_scalar(2.0);
                }
                println!("Thread {} completed operations", i);
            })
        })
        .collect();
    
    for handle in handles {
        handle.join().unwrap();
    }
    
    let duration = start.elapsed();
    println!("Concurrent operations completed in: {:.2}ms", duration.as_secs_f64() * 1000.0);
}