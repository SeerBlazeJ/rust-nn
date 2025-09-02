use crate::matrix::Matrix;

pub fn test_matrix_correctness() {
    println!("\n=== Mathematical Correctness Tests ===");
    
    // Test matrix multiplication correctness
    let a = Matrix::new(2, 2);
    let mut a_manual = a.clone();
    a_manual.values[0][0] = 1.0;
    a_manual.values[0][1] = 2.0;
    a_manual.values[1][0] = 3.0;
    a_manual.values[1][1] = 4.0;
    
    let b = Matrix::new(2, 2);
    let mut b_manual = b.clone();
    b_manual.values[0][0] = 5.0;
    b_manual.values[0][1] = 6.0;
    b_manual.values[1][0] = 7.0;
    b_manual.values[1][1] = 8.0;
    
    let result = &a_manual * &b_manual;
    
    // Expected: [[19, 22], [43, 50]]
    let expected = vec![vec![19.0, 22.0], vec![43.0, 50.0]];
    
    println!("Matrix multiplication test:");
    println!("  Result: [{:.0}, {:.0}], [{:.0}, {:.0}]", 
             result.values[0][0], result.values[0][1], 
             result.values[1][0], result.values[1][1]);
    println!("  Expected: [{:.0}, {:.0}], [{:.0}, {:.0}]", 
             expected[0][0], expected[0][1], 
             expected[1][0], expected[1][1]);
    
    let correct = result.values[0][0] == expected[0][0] && 
                  result.values[0][1] == expected[0][1] &&
                  result.values[1][0] == expected[1][0] && 
                  result.values[1][1] == expected[1][1];
    println!("  ✓ Matrix multiplication: {}", if correct { "PASSED" } else { "FAILED" });
    
    // Test ReLU correctness
    let mut test_matrix = Matrix::new(2, 2);
    test_matrix.values[0][0] = -1.0;
    test_matrix.values[0][1] = 2.0;
    test_matrix.values[1][0] = -3.0;
    test_matrix.values[1][1] = 4.0;
    
    let relu_result = test_matrix.relu();
    let relu_correct = relu_result.values[0][0] == 0.0 &&
                       relu_result.values[0][1] == 2.0 &&
                       relu_result.values[1][0] == 0.0 &&
                       relu_result.values[1][1] == 4.0;
    println!("  ✓ ReLU activation: {}", if relu_correct { "PASSED" } else { "FAILED" });
    
    // Test MSE loss correctness
    let pred = Matrix::new(1, 2);
    let mut pred_manual = pred.clone();
    pred_manual.values[0][0] = 1.0;
    pred_manual.values[0][1] = 2.0;
    
    let target = Matrix::new(1, 2);
    let mut target_manual = target.clone();
    target_manual.values[0][0] = 3.0;
    target_manual.values[0][1] = 4.0;
    
    let mse = pred_manual.mse_loss(&target_manual);
    let expected_mse = ((1.0-3.0).powi(2) + (2.0-4.0).powi(2)) / 2.0; // Should be 4.0
    
    println!("  MSE Loss - Result: {:.2}, Expected: {:.2}", mse, expected_mse);
    println!("  ✓ MSE loss: {}", if (mse - expected_mse).abs() < 0.001 { "PASSED" } else { "FAILED" });
}

pub fn test_parallel_consistency() {
    println!("\n=== Parallel Consistency Tests ===");
    
    // Test that parallel operations give same results as sequential
    let size = 32;
    let a = Matrix::random(size, size);
    let b = Matrix::random(size, size);
    
    // Run the same operations multiple times to check consistency
    let results: Vec<Matrix> = (0..5)
        .map(|_| &a * &b)
        .collect();
    
    // Check all results are identical
    let mut all_same = true;
    for i in 1..results.len() {
        for row in 0..size {
            for col in 0..size {
                if (results[0].values[row][col] - results[i].values[row][col]).abs() > 0.0001 {
                    all_same = false;
                    break;
                }
            }
            if !all_same { break; }
        }
        if !all_same { break; }
    }
    
    println!("  ✓ Parallel consistency: {}", if all_same { "PASSED" } else { "FAILED" });
    
    // Test ReLU consistency
    let relu_results: Vec<Matrix> = (0..3)
        .map(|_| a.relu())
        .collect();
    
    let relu_consistent = relu_results.iter().all(|r| {
        r.values.iter().zip(&relu_results[0].values).all(|(r1, r0)| {
            r1.iter().zip(r0).all(|(v1, v0)| (v1 - v0).abs() < 0.0001)
        })
    });
    
    println!("  ✓ ReLU consistency: {}", if relu_consistent { "PASSED" } else { "FAILED" });
}