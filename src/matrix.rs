use rand::{self, random_range};
use std::ops::{Add, Index, Mul, Sub};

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
        let mut values = vec![vec![0.0f32; d0]; d1];
        for k in 0..d1 {
            for l in 0..d0 {
                values[k][l] = random_range(-0.1f32..0.1);
            }
        }
        Matrix { d1, d0, values }
    }

    //Dot product
    pub fn dot_product(&self, other: &Matrix) -> f32 {
        let mut dp = 0.0f32;
        for k in 0..self.d1 {
            for l in 0..self.d0 {
                dp += self[k][l] * other[k][l];
            }
        }
        dp
    }

    pub fn transpose(&self) -> Matrix {
        let mut result = Matrix::new(self.d0, self.d1);
        for k in 0..self.d1 {
            for l in 0..self.d0 {
                result.values[l][k] = self.values[k][l];
            }
        }
        result
    }

    // sigmoid - relu hybrid function
    pub fn relu(&self) -> Matrix {
        let mut values = vec![vec![0.0f32; self.d0]; self.d1];
        for k in 0..self.d1 {
            for l in 0..self.d0 {
                values[k][l] = self[k][l].max(0.0); // Simple ReLU
            }
        }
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

    pub fn mse_grad(&self, target: &Matrix) -> Matrix {
        if self.d1 != target.d1 || self.d0 != target.d0 {
            panic!("ERROR: Shapes mismatch for MSE grad function.");
        }
        let num_elements = self.d0 * self.d1;
        let mut result = Matrix::new(self.d1, self.d0);
        for k in 0..self.d1 {
            for l in 0..self.d0 {
                result.values[k][l] =
                    2f32 * ((self.values[k][l] - target.values[k][l]) / num_elements as f32);
            }
        }
        result
    }

    pub fn mul_scalar(&self, value: f32) -> Matrix {
        let mut result = vec![vec![0.0f32; self.d0]; self.d1];
        for k in 0..self.d1 {
            for l in 0..self.d0 {
                result[k][l] = self[k][l] * value;
            }
        }
        return Matrix {
            d0: self.d0,
            d1: self.d1,
            values: result,
        };
    }

    // Derivative of your sigmoid-ReLU hybrid
    pub fn relu_deriv(&self) -> Matrix {
        let mut deriv = Matrix::new(self.d1, self.d0);
        for k in 0..self.d1 {
            for l in 0..self.d0 {
                deriv.values[k][l] = if self.values[k][l] > 0.0 { 1.0 } else { 0.0 };
            }
        }
        deriv
    }
}

impl Mul for &Matrix {
    type Output = Matrix;

    fn mul(self, rhs: Self) -> Self::Output {
        let mut result = vec![vec![0.0f32; rhs.d0]; self.d1];
        if self.d0 != rhs.d1 {
            panic!(
                "Matrix multiplication not possible due to incompatibility, the propgram will stop now"
            );
        }
        for i in 0..self.d1 {
            // rows of A's matrix
            for j in 0..self.d0 {
                // cols of B's matrix
                let mut sum = 0.0f32;
                for k in 0..self.d0 {
                    // inner dimension (cols of A = rows of B)
                    sum += self.values[i][k] * rhs.values[k][j];
                }
                result[i][j] = sum;
            }
        }

        Matrix {
            d1: rhs.d1,
            d0: rhs.d0,
            values: result,
        }
    }
}

impl Add for &Matrix {
    type Output = Matrix;
    fn add(self, rhs: Self) -> Self::Output {
        let mut ans = Matrix::new(self.d1, self.d0);
        if self.d0 != rhs.d0 || self.d1 != rhs.d1 {
            panic!("ERROR: constraint not satisfiend for matrix addition, exitting the program...");
        }
        for k in 0..self.d1 {
            for l in 0..self.d0 {
                ans.values[k][l] = self.values[k][l] + rhs.values[k][l];
            }
        }
        ans
    }
}

impl Sub for &Matrix {
    type Output = Matrix;
    fn sub(self, rhs: Self) -> Self::Output {
        let mut ans = Matrix::new(self.d1, self.d0);
        if self.d0 != rhs.d0 || self.d1 != rhs.d1 {
            panic!("ERROR: constraint not satisfiend for matrix addition, exitting the program...");
        }
        for k in 0..self.d1 {
            for l in 0..self.d0 {
                ans.values[k][l] = self.values[k][l] - rhs.values[k][l];
            }
        }
        ans
    }
}

// Implement Index for row access
impl Index<usize> for Matrix {
    type Output = Vec<f32>;

    fn index(&self, index: usize) -> &Self::Output {
        &self.values[index]
    }
}
