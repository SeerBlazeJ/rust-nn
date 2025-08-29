mod matrix;
use matrix::Matrix;

mod neurons;
use neurons::Neuron;

mod layer;
use layer::NetworkLayer;

fn main() {
    // Matrix dimensions (keep small for test)
    let d1 = 32;
    let d0 = 32;

    // Create input layer (e.g., 2 neurons)
    let input_layer = NetworkLayer::new(3, d1, d0);

    // Create 10 hidden layers (each with 3 neurons)
    let mut hidden_layers: Vec<NetworkLayer> = Vec::with_capacity(6);
    for _ in 0..6 {
        hidden_layers.push(NetworkLayer::new(3, d1, d0));
    }

    // Create output layer (e.g., 1 neuron)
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

    // Training loop
    for epoch in 0..epochs {
        // Generate random input and target (task: learn to double input)
        let input_data = Matrix::random(d1, d0);
        let target = input_data.mul_scalar(2.0);

        // --- Forward pass ---
        let mut current_output = input_layer.forward(&input_data);
        for hidden in &hidden_layers {
            current_output = hidden.forward(&current_output);
        }
        let final_output = output_layer.forward(&current_output);

        // --- Loss ---
        let loss = final_output.mse_loss(&target);
        println!("Epoch {} - Loss: {}", epoch + 1, loss);

        // --- Backward pass ---
        let mut grad = final_output.mse_grad(&target);
        grad = output_layer.backward(&grad, learning_rate);

        for hidden in hidden_layers.iter().rev() {
            grad = hidden.backward(&grad, learning_rate);
        }
        // Input layer backward if desired (comment out if input layer is fixed)
        //input_layer.backward(&grad, learning_rate);
    }
}
