use rand::{self, random_range};
use std::ops::{Add, Index, Mul, Sub};

#[derive(Debug, PartialEq, Clone)]
pub struct SequentialMatrix {
    pub d1: usize,
    pub d0: usize,
    pub values: Vec<Vec<f32>>,
}

impl SequentialMatrix {
    pub fn new(d1: usize, d0: usize) -> SequentialMatrix {
        let values = vec![vec![0.0f32; d0]; d1];
        SequentialMatrix { d1, d0, values }
    }

    pub fn random(d1: usize, d0: usize) -> SequentialMatrix {
        let mut values = vec![vec![0.0f32; d0]; d1];
        for k in 0..d1 {
            for l in 0..d0 {
                values[k][l] = random_range(-0.1f32..0.1);
            }
        }
        SequentialMatrix { d1, d0, values }
    }

    pub fn dot_product(&self, other: &SequentialMatrix) -> f32 {
        let mut dp = 0.0f32;
        for k in 0..self.d1 {
            for l in 0..self.d0 {
                dp += self[k][l] * other[k][l];
            }
        }
        dp
    }

    pub fn transpose(&self) -> SequentialMatrix {
        let mut result = SequentialMatrix::new(self.d0, self.d1);
        for k in 0..self.d1 {
            for l in 0..self.d0 {
                result.values[l][k] = self.values[k][l];
            }
        }
        result
    }

    pub fn relu(&self) -> SequentialMatrix {
        let mut values = vec![vec![0.0f32; self.d0]; self.d1];
        for k in 0..self.d1 {
            for l in 0..self.d0 {
                values[k][l] = self[k][l].max(0.0);
            }
        }
        SequentialMatrix {
            d0: self.d0,
            d1: self.d1,
            values,
        }
    }

    pub fn mse_loss(&self, target: &SequentialMatrix) -> f32 {
        if self.d1 != target.d1 || self.d0 != target.d0 {
            panic!("ERROR: Shapes mismatch for MSE loss function.");
        }
        let mut loss = 0f32;
        let num_elem = self.d1 * self.d0;
        for k in 0..self.d1 {
            for l in 0..self.d0 {
                let diff = self.values[k][l] - target.values[k][l];
                loss += diff * diff;
            }
        }
        loss / num_elem as f32
    }

    pub fn mul_scalar(&self, value: f32) -> SequentialMatrix {
        let mut result = vec![vec![0.0f32; self.d0]; self.d1];
        for k in 0..self.d1 {
            for l in 0..self.d0 {
                result[k][l] = self[k][l] * value;
            }
        }
        SequentialMatrix {
            d0: self.d0,
            d1: self.d1,
            values: result,
        }
    }
}

impl Mul for &SequentialMatrix {
    type Output = SequentialMatrix;

    fn mul(self, rhs: Self) -> Self::Output {
        if self.d0 != rhs.d1 {
            panic!("Matrix multiplication not possible due to incompatibility");
        }
        let mut result = vec![vec![0.0f32; rhs.d0]; self.d1];
        for i in 0..self.d1 {
            for j in 0..rhs.d0 {
                let mut sum = 0.0f32;
                for k in 0..self.d0 {
                    sum += self.values[i][k] * rhs.values[k][j];
                }
                result[i][j] = sum;
            }
        }

        SequentialMatrix {
            d1: self.d1,
            d0: rhs.d0,
            values: result,
        }
    }
}

impl Add for &SequentialMatrix {
    type Output = SequentialMatrix;
    fn add(self, rhs: Self) -> Self::Output {
        if self.d0 != rhs.d0 || self.d1 != rhs.d1 {
            panic!("ERROR: constraint not satisfied for matrix addition");
        }
        let mut ans = SequentialMatrix::new(self.d1, self.d0);
        for k in 0..self.d1 {
            for l in 0..self.d0 {
                ans.values[k][l] = self.values[k][l] + rhs.values[k][l];
            }
        }
        ans
    }
}

impl Index<usize> for SequentialMatrix {
    type Output = Vec<f32>;

    fn index(&self, index: usize) -> &Self::Output {
        &self.values[index]
    }
}