use crate::Matrix;
use rayon::prelude::*;
use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use once_cell::sync::Lazy;

static VISITED: Lazy<Arc<Mutex<HashSet<usize>>>> = Lazy::new(|| Arc::new(Mutex::new(HashSet::new())));

pub struct Neuron {
    pub previous: Vec<Arc<Mutex<Neuron>>>,
    pub weights: Matrix,
    pub biases: Matrix,
    pub val: Matrix,
    pub next: Vec<Arc<Mutex<Neuron>>>,
}

#[allow(unused)]
impl Neuron {
    pub fn new(d1_size: usize, d0_size: usize) -> Arc<Mutex<Self>> {
        Arc::new(Mutex::new(Neuron {
            previous: Vec::new(),
            weights: Matrix::random(d1_size, d0_size), // Random weights
            biases: Matrix::random(d1_size, d0_size),  // Zero biases
            val: Matrix::new(1, 1),                    // Dummy init
            next: Vec::new(),
        }))
    }

    pub fn add_previous(this: &Arc<Mutex<Self>>, prev: &Arc<Mutex<Neuron>>) {
        this.lock().unwrap().previous.push(prev.clone());
        prev.lock().unwrap().next.push(this.clone());
    }

    pub fn add_next(this: &Arc<Mutex<Self>>, next: &Arc<Mutex<Self>>) {
        this.lock().unwrap().next.push(next.clone());
        next.lock().unwrap().previous.push(this.clone());
    }

    pub fn eval(this: &Arc<Mutex<Self>>) {
        let ptr = Arc::as_ptr(this) as usize;
        {
            let mut visited = VISITED.lock().unwrap();
            if visited.contains(&ptr) {
                panic!("Cycle detected in neuron graph!");
            }
            visited.insert(ptr);
        }
        
        let previous_neurons = {
            let this_guard = this.lock().unwrap();
            if this_guard.previous.is_empty() {
                // Handling the case for input neuron
                drop(this_guard);
                VISITED.lock().unwrap().remove(&ptr);
                return;
            }
            this_guard.previous.clone()
        };

        // Evaluate all the previous neurons (could be parallelized but maintaining sequential for dependencies)
        for prev in &previous_neurons {
            Self::eval(prev);
        }

        // Calculate weighted sum with parallel processing
        let weighted_sums: Vec<Matrix> = previous_neurons
            .par_iter()
            .map(|prev| {
                let prev_val = prev.lock().unwrap().val.clone();
                let weights = this.lock().unwrap().weights.clone();
                &prev_val * &weights
            })
            .collect();

        let mut this_guard = this.lock().unwrap();
        let mut sum = Matrix::new(this_guard.weights.d1, this_guard.weights.d0);
        for weighted in &weighted_sums {
            sum = &sum + weighted;
        }
        sum = &sum + &this_guard.biases;
        this_guard.val = sum.relu();
        drop(this_guard);
        
        VISITED.lock().unwrap().remove(&ptr);
    }

    pub fn set_val(this: &Arc<Mutex<Self>>, val: Matrix) {
        this.lock().unwrap().val = val
    }

    pub fn backward(this: &Arc<Mutex<Self>>, grad_output: Matrix, learning_rate: f32) {
        let (previous_neurons, local_grad, weights_transpose) = {
            let mut this_guard = this.lock().unwrap();
            let prev = this_guard.previous.clone();
            let local_grad = &grad_output * (&this_guard.val.relu_deriv());
            
            // Update weights and biases with parallel computation
            let weight_updates: Vec<Matrix> = prev
                .par_iter()
                .map(|previous| {
                    let prev_val = previous.lock().unwrap().val.clone();
                    &prev_val.transpose() * &local_grad
                })
                .collect();

            for grad_weights in &weight_updates {
                this_guard.weights = &this_guard.weights - &(grad_weights.mul_scalar(learning_rate));
            }
            
            let grad_biases = local_grad.clone();
            this_guard.biases = &this_guard.biases - &grad_biases.mul_scalar(learning_rate);
            
            let weights_transpose = this_guard.weights.transpose();
            (prev, local_grad, weights_transpose)
        };

        // Propagate to previous neurons in parallel
        previous_neurons
            .par_iter()
            .for_each(|prev| {
                let grad_prev = &local_grad * &weights_transpose;
                Self::backward(prev, grad_prev, learning_rate);
            });
    }
}
