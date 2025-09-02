use crate::{Neuron, matrix::Matrix};
use rayon::prelude::*;
use std::sync::{Arc, Mutex};

pub struct NetworkLayer {
    neurons: Vec<Arc<Mutex<Neuron>>>,
    num_neurons: u16,
}
// functionality to connect multiple layers to build hidden layers
impl NetworkLayer {
    pub fn new(num_neurons: u16, d1: usize, d0: usize) -> Self {
        if num_neurons == 0 {
            panic!("Layer must have at least 1 neuron");
        }
        let mut new = NetworkLayer {
            neurons: Vec::new(),
            num_neurons,
        };
        for _ in 0..num_neurons {
            new.neurons.push(Neuron::new(d1, d0));
        }
        new
    }

    pub fn forward(&self, input: &Matrix) -> Matrix {
        if self.neurons.is_empty() {
            panic!("No neurons found in layer to work with!")
        }
        
        // Set input values for all neurons in parallel
        self.neurons
            .par_iter()
            .for_each(|neuron| {
                Neuron::set_val(neuron, input.clone());
            });

        // Evaluate neurons in parallel (they share the same input)
        let outputs: Vec<Matrix> = self.neurons
            .par_iter()
            .map(|neuron| {
                Neuron::eval(neuron);
                neuron.lock().unwrap().val.clone()
            })
            .collect();

        // Combine outputs (averaging)
        let mut combined = outputs[0].clone();
        for out in &outputs[1..] {
            combined = &combined + out;
        }
        combined.mul_scalar(1.0 / self.num_neurons as f32)
    }

    pub fn backward(&self, grad_output: &Matrix, learning_rate: f32) -> Matrix {
        if self.neurons.is_empty() {
            panic!("No neuron are available to propagate backwards to");
        }
        
        // Process gradients for all neurons in parallel
        let grad_inputs: Vec<Matrix> = self.neurons
            .par_iter()
            .map(|neuron| {
                let neuron_grad = grad_output.clone();
                let weights_transpose = {
                    let neuron_guard = neuron.lock().unwrap();
                    neuron_guard.weights.transpose()
                };
                let grad_input = &neuron_grad * &weights_transpose;
                
                // Perform backward pass for this neuron
                Neuron::backward(neuron, neuron_grad, learning_rate);
                grad_input
            })
            .collect();
            
        // Combine gradients (averaging)
        let mut combined_grad = grad_inputs[0].clone();
        for grad in &grad_inputs[1..] {
            combined_grad = &combined_grad + grad;
        }
        combined_grad.mul_scalar(1.0 / self.num_neurons as f32)
    }

    pub fn connect_next(this: &Self, next: &Self) {
        for this_neuron in &this.neurons {
            for next_neuron in &next.neurons {
                Neuron::add_next(this_neuron, next_neuron);
            }
        }
    }
}
