use rand::{self, random_range};
use rayon::prelude::*;
use std::ops::{Add, Index, Mul, Sub};
use std::sync::{Arc, Mutex};

//d1: cols for matrix multoplication [kept square matrix to keep it easy]
//d0: sub-cluster of all tokens, for threading

#[derive(Debug, PartialEq, Clone)]
pub struct Matrix {
    pub d1: usize,
    pub d0: usize,
    pub values: Vec<Vec<f32>>,
}

impl Matrix {
    // functin to create a new matrix with zero values
    pub fn new(d1: usize, d0: usize) -> Matrix {
        let values = vec![vec![0.0f32; d0]; d1];
        Matrix { d1, d0, values }
    }

    // functin to create a new matrix with random values
    pub fn random(d1: usize, d0: usize) -> Matrix {
        let values: Vec<Vec<f32>> = (0..d1)
            .into_par_iter()
            .map(|_| {
                (0..d0)
                    .map(|_| random_range(-0.1f32..0.1))
                    .collect()
            })
            .collect();
        Matrix { d1, d0, values }
    }

    //Dot product
    pub fn dot_product(&self, other: &Matrix) -> f32 {
        (0..self.d1)
            .into_par_iter()
            .map(|k| {
                (0..self.d0)
                    .map(|l| self[k][l] * other[k][l])
                    .sum::<f32>()
            })
            .sum()
    }

    pub fn transpose(&self) -> Matrix {
        let mut result = Matrix::new(self.d0, self.d1);
        result.values
            .par_iter_mut()
            .enumerate()
            .for_each(|(l, row)| {
                for k in 0..self.d1 {
                    row[k] = self.values[k][l];
                }
            });
        result
    }

    // sigmoid - relu hybrid function
    pub fn relu(&self) -> Matrix {
        let values: Vec<Vec<f32>> = self.values
            .par_iter()
            .map(|row| {
                row.iter()
                    .map(|&val| val.max(0.0))
                    .collect()
            })
            .collect();
        Matrix {
            d0: self.d0,
            d1: self.d1,
            values,
        }
    }

    pub fn mse_loss(&self, target: &Matrix) -> f32 {
        if self.d1 != target.d1 || self.d0 != target.d0 {
            panic!("ERROR: Shapes mismatch for MSE loss function.");
        }
        let num_elem = self.d1 * self.d0;
        let loss: f32 = self.values
            .par_iter()
            .zip(&target.values)
            .map(|(self_row, target_row)| {
                self_row
                    .iter()
                    .zip(target_row)
                    .map(|(&s, &t)| {
                        let diff = s - t;
                        diff * diff
                    })
                    .sum::<f32>()
            })
            .sum();
        loss / num_elem as f32
    }

    pub fn mse_grad(&self, target: &Matrix) -> Matrix {
        if self.d1 != target.d1 || self.d0 != target.d0 {
            panic!("ERROR: Shapes mismatch for MSE grad function.");
        }
        let num_elements = self.d0 * self.d1;
        let values: Vec<Vec<f32>> = self.values
            .par_iter()
            .zip(&target.values)
            .map(|(self_row, target_row)| {
                self_row
                    .iter()
                    .zip(target_row)
                    .map(|(&s, &t)| {
                        2f32 * ((s - t) / num_elements as f32)
                    })
                    .collect()
            })
            .collect();
        Matrix {
            d1: self.d1,
            d0: self.d0,
            values,
        }
    }

    pub fn mul_scalar(&self, value: f32) -> Matrix {
        let values: Vec<Vec<f32>> = self.values
            .par_iter()
            .map(|row| {
                row.iter()
                    .map(|&val| val * value)
                    .collect()
            })
            .collect();
        Matrix {
            d0: self.d0,
            d1: self.d1,
            values,
        }
    }

    // Derivative of your sigmoid-ReLU hybrid
    pub fn relu_deriv(&self) -> Matrix {
        let values: Vec<Vec<f32>> = self.values
            .par_iter()
            .map(|row| {
                row.iter()
                    .map(|&val| if val > 0.0 { 1.0 } else { 0.0 })
                    .collect()
            })
            .collect();
        Matrix {
            d1: self.d1,
            d0: self.d0,
            values,
        }
    }
}

impl Mul for &Matrix {
    type Output = Matrix;

    fn mul(self, rhs: Self) -> Self::Output {
        if self.d0 != rhs.d1 {
            panic!(
                "Matrix multiplication not possible due to incompatibility, the propgram will stop now"
            );
        }
        
        let values: Vec<Vec<f32>> = (0..self.d1)
            .into_par_iter()
            .map(|i| {
                (0..rhs.d0)
                    .map(|j| {
                        (0..self.d0)
                            .map(|k| self.values[i][k] * rhs.values[k][j])
                            .sum()
                    })
                    .collect()
            })
            .collect();

        Matrix {
            d1: self.d1,
            d0: rhs.d0,
            values,
        }
    }
}

impl Add for &Matrix {
    type Output = Matrix;
    fn add(self, rhs: Self) -> Self::Output {
        if self.d0 != rhs.d0 || self.d1 != rhs.d1 {
            panic!("ERROR: constraint not satisfiend for matrix addition, exitting the program...");
        }
        let values: Vec<Vec<f32>> = self.values
            .par_iter()
            .zip(&rhs.values)
            .map(|(self_row, rhs_row)| {
                self_row
                    .iter()
                    .zip(rhs_row)
                    .map(|(&s, &r)| s + r)
                    .collect()
            })
            .collect();
        Matrix {
            d1: self.d1,
            d0: self.d0,
            values,
        }
    }
}

impl Sub for &Matrix {
    type Output = Matrix;
    fn sub(self, rhs: Self) -> Self::Output {
        if self.d0 != rhs.d0 || self.d1 != rhs.d1 {
            panic!("ERROR: constraint not satisfiend for matrix addition, exitting the program...");
        }
        let values: Vec<Vec<f32>> = self.values
            .par_iter()
            .zip(&rhs.values)
            .map(|(self_row, rhs_row)| {
                self_row
                    .iter()
                    .zip(rhs_row)
                    .map(|(&s, &r)| s - r)
                    .collect()
            })
            .collect();
        Matrix {
            d1: self.d1,
            d0: self.d0,
            values,
        }
    }
}

// Implement Index for row access
impl Index<usize> for Matrix {
    type Output = Vec<f32>;

    fn index(&self, index: usize) -> &Self::Output {
        &self.values[index]
    }
}
