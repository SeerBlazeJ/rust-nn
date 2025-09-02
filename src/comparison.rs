use crate::matrix::Matrix;
use crate::sequential_matrix::SequentialMatrix;
use std::time::Instant;
use std::fs::File;
use std::io::Write;

pub fn run_performance_comparison() {
    println!("\n=== Performance Comparison: Parallel vs Sequential ===");
    
    let mut results = Vec::new();
    results.push("Performance Comparison: Parallel vs Sequential Implementation\n".to_string());
    results.push("=".repeat(60) + "\n");
    
    // Test different matrix sizes
    let sizes = vec![32, 64, 128];
    
    for &size in &sizes {
        results.push(format!("\nMatrix size: {}x{}\n", size, size));
        println!("\nTesting matrix size: {}x{}", size, size);
        
        // Create test matrices
        let parallel_a = Matrix::random(size, size);
        let parallel_b = Matrix::random(size, size);
        
        // Convert to sequential matrices (copy values)
        let mut sequential_a = SequentialMatrix::new(size, size);
        let mut sequential_b = SequentialMatrix::new(size, size);
        for i in 0..size {
            for j in 0..size {
                sequential_a.values[i][j] = parallel_a.values[i][j];
                sequential_b.values[i][j] = parallel_b.values[i][j];
            }
        }
        
        // Test Matrix Multiplication
        let start = Instant::now();
        let _parallel_result = &parallel_a * &parallel_b;
        let parallel_time = start.elapsed();
        
        let start = Instant::now();
        let _sequential_result = &sequential_a * &sequential_b;
        let sequential_time = start.elapsed();
        
        let speedup = sequential_time.as_secs_f64() / parallel_time.as_secs_f64();
        
        let result_line = format!("  Matrix Multiplication:\n    Parallel:   {:.2}ms\n    Sequential: {:.2}ms\n    Speedup:    {:.2}x\n",
                                 parallel_time.as_secs_f64() * 1000.0,
                                 sequential_time.as_secs_f64() * 1000.0,
                                 speedup);
        results.push(result_line.clone());
        print!("{}", result_line);
        
        // Test ReLU Activation
        let start = Instant::now();
        let _parallel_relu = parallel_a.relu();
        let parallel_relu_time = start.elapsed();
        
        let start = Instant::now();
        let _sequential_relu = sequential_a.relu();
        let sequential_relu_time = start.elapsed();
        
        let relu_speedup = sequential_relu_time.as_secs_f64() / parallel_relu_time.as_secs_f64();
        
        let relu_line = format!("  ReLU Activation:\n    Parallel:   {:.2}ms\n    Sequential: {:.2}ms\n    Speedup:    {:.2}x\n",
                               parallel_relu_time.as_secs_f64() * 1000.0,
                               sequential_relu_time.as_secs_f64() * 1000.0,
                               relu_speedup);
        results.push(relu_line.clone());
        print!("{}", relu_line);
        
        // Test MSE Loss
        let start = Instant::now();
        let _parallel_loss = parallel_a.mse_loss(&parallel_b);
        let parallel_loss_time = start.elapsed();
        
        let start = Instant::now();
        let _sequential_loss = sequential_a.mse_loss(&sequential_b);
        let sequential_loss_time = start.elapsed();
        
        let loss_speedup = sequential_loss_time.as_secs_f64() / parallel_loss_time.as_secs_f64();
        
        let loss_line = format!("  MSE Loss:\n    Parallel:   {:.2}ms\n    Sequential: {:.2}ms\n    Speedup:    {:.2}x\n",
                               parallel_loss_time.as_secs_f64() * 1000.0,
                               sequential_loss_time.as_secs_f64() * 1000.0,
                               loss_speedup);
        results.push(loss_line.clone());
        print!("{}", loss_line);
    }
    
    // Add system information
    let cpu_info = format!("\nSystem Information:\n  CPU Cores: {}\n  Rayon Threads: {}\n",
                          num_cpus::get(),
                          rayon::current_num_threads());
    results.push(cpu_info.clone());
    print!("{}", cpu_info);
    
    // Write results to file
    let mut file = File::create("performance_comparison.txt").expect("Could not create output file");
    for line in &results {
        file.write_all(line.as_bytes()).expect("Could not write to file");
    }
    
    println!("\n✓ Results saved to: performance_comparison.txt");
}