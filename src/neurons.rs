use crate::Matrix;
// use rayon::prelude::*;
use std::collections::HashSet;
use std::thread_local;
use std::{cell::RefCell, rc::Rc};
thread_local! {
    static VISITED: RefCell<HashSet<usize>> = RefCell::new(HashSet::new());
}

pub struct Neuron {
    pub previous: Vec<Rc<RefCell<Neuron>>>,
    pub weights: Matrix,
    pub biases: Matrix,
    pub val: Matrix,
    pub next: Vec<Rc<RefCell<Neuron>>>,
}

#[allow(unused)]
impl Neuron {
    pub fn new(d1_size: usize, d0_size: usize) -> Rc<RefCell<Self>> {
        Rc::new(RefCell::new(Neuron {
            previous: Vec::new(),
            weights: Matrix::random(d1_size, d0_size), // Random weights
            biases: Matrix::random(d1_size, d0_size),  // Zero biases
            val: Matrix::new(1, 1),                    // Dummy init
            next: Vec::new(),
        }))
    }

    pub fn add_previous(this: &Rc<RefCell<Self>>, prev: &Rc<RefCell<Neuron>>) {
        this.borrow_mut().previous.push(prev.clone());
        prev.borrow_mut().next.push(this.clone());
    }

    pub fn add_next(this: &Rc<RefCell<Self>>, next: &Rc<RefCell<Self>>) {
        this.borrow_mut().next.push(next.clone());
        next.borrow_mut().previous.push(this.clone());
    }

    pub fn eval(this: &Rc<RefCell<Self>>) {
        let ptr = Rc::as_ptr(this) as usize;
        VISITED.with(|v| {
            let mut visited = v.borrow_mut();
            if visited.contains(&ptr) {
                panic!("Cycle detected in neuron graph!");
            }
            visited.insert(ptr);
        });
        {
            let mut this_mut = this.borrow_mut();
            if this_mut.previous.is_empty() {
                // Handling the case for input neuron
                drop(this_mut);
                VISITED.with(|v| v.borrow_mut().remove(&ptr));
                return;
            }

            //evaluating all the previous neurons recursively
            for prev in this_mut.previous.clone().iter() {
                Self::eval(prev);
            }
            // weighted sums calculation
            let mut sum = Matrix::new(this_mut.weights.d1, this_mut.weights.d0);
            for prev in this_mut.previous.iter() {
                let prev_val = prev.borrow().val.clone();
                let weighted = &prev_val * &this_mut.weights;
                sum = &sum + &weighted;
            }
            sum = &sum + &this_mut.biases;
            this_mut.val = sum.relu();
        }
        VISITED.with(|v| v.borrow_mut().remove(&ptr));
    }

    pub fn set_val(this: &Rc<RefCell<Self>>, val: Matrix) {
        this.borrow_mut().val = val
    }

    pub fn backward(this: &Rc<RefCell<Self>>, grad_output: Matrix, learning_rate: f32) {
        let mut this_mut = this.borrow_mut();
        let prev = this_mut.previous.clone();
        let local_grad = &grad_output * (&this_mut.val.relu_deriv());
        // Update weights and biases
        for previous in prev.iter() {
            let prev_val = previous.borrow().val.clone();
            let grad_weights = &prev_val.transpose() * &local_grad;
            this_mut.weights = &this_mut.weights - &(grad_weights.mul_scalar(learning_rate));
        }
        let grad_biases = local_grad.clone();
        this_mut.biases = &this_mut.biases - &grad_biases.mul_scalar(learning_rate);

        //propagate to previous neurons
        for prev in prev.iter() {
            let grad_prev = &local_grad * &this_mut.weights.transpose();
            Self::backward(prev, grad_prev, learning_rate);
        }
    }
}
