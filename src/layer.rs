use crate::{Neuron, matrix::Matrix};
use std::{cell::RefCell, rc::Rc};

pub struct NetworkLayer {
    neurons: Vec<Rc<RefCell<Neuron>>>,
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
        // Assuming input shape matches first neuron's expected input
        let mut outputs = Vec::with_capacity(self.num_neurons as usize);
        for neuron in &self.neurons {
            Neuron::set_val(neuron, input.clone());
            Neuron::eval(neuron);
            outputs.push(neuron.borrow().val.clone());
        }
        let mut combined = outputs[0].clone(); // Start with first
        for out in &outputs[1..] {
            combined = &combined + &out; // Fixed: use .add() for element-wise sum
        }
        combined = combined.mul_scalar(1.0 / self.num_neurons as f32); // Average
        combined
    }

    pub fn backward(&self, grad_output: &Matrix, learning_rate: f32) -> Matrix {
        if self.neurons.is_empty() {
            panic!("No neuron are available to propagarte backwards to");
        }
        let mut grad_inputs = Vec::with_capacity(self.num_neurons as usize);
        for neuron in &self.neurons {
            let neuron_grad = grad_output.clone();
            let grad_input = &neuron_grad * &(neuron.borrow_mut().weights.transpose());
            Neuron::backward(&neuron, neuron_grad, learning_rate);
            grad_inputs.push(grad_input);
        }
        let mut combined_grad = grad_inputs[0].clone(); // Start with first
        for grad in &grad_inputs[1..] {
            combined_grad = &combined_grad + &grad; // Fixed: average like forward
        }
        combined_grad = combined_grad.mul_scalar(1.0 / self.num_neurons as f32);
        combined_grad
    }

    pub fn connect_next(this: &Self, next: &Self) {
        for this_neuron in &this.neurons {
            for next_neuron in &next.neurons {
                Neuron::add_next(this_neuron, next_neuron);
            }
        }
    }
}
