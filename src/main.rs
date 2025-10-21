use std::fmt::Debug;
use std::ops::{Add, Index, IndexMut, Mul, Sub};

/// A row-major matrix struct.
#[derive(Debug, Clone, PartialEq)]
struct Matrix<T> {
    rows: usize,
    cols: usize,
    data: Vec<T>,
}

/// Trait bounds for the numeric types our matrix can hold.
/// We need Default (for zero), Copy, and the standard math operations.
type Num = f64; // Using f64 as a concrete type for the example.
                // For a fully generic version, use the bounds below.
/*
type Num = T
where
    T: Copy
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Default
        + 'static;
*/

// --- Matrix Implementation ---

impl<T> Matrix<T>
where
    T: Copy
        + Add<Output = T>
        + Sub<Output = T>
        + Mul<Output = T>
        + Default
        + 'static,
{
    /// Creates a new matrix filled with T::default() (e.g., 0.0).
    fn new(rows: usize, cols: usize) -> Self {
        Matrix {
            rows,
            cols,
            data: vec![T::default(); rows * cols],
        }
    }

    /// Creates a new matrix from existing data.
    #[allow(dead_code)] // Keep for tests/examples
    fn from_data(rows: usize, cols: usize, data: Vec<T>) -> Self {
        assert_eq!(rows * cols, data.len());
        Matrix { rows, cols, data }
    }

    /// Standard O(n^3) matrix multiplication.
    /// This serves as the base case for Strassen's.
    fn naive_multiply(&self, other: &Self) -> Self {
        assert_eq!(self.cols, other.rows);
        let mut result = Matrix::new(self.rows, other.cols);
        for i in 0..self.rows {
            for j in 0..other.cols {
                let mut sum = T::default();
                for k in 0..self.cols {
                    sum = sum + self[(i, k)] * other[(k, j)];
                }
                result[(i, j)] = sum;
            }
        }
        result
    }

    /// Matrix addition.
    fn add(&self, other: &Self) -> Self {
        assert_eq!(self.rows, other.rows);
        assert_eq!(self.cols, other.cols);
        let mut result = Matrix::new(self.rows, self.cols);
        for i in 0..self.data.len() {
            result.data[i] = self.data[i] + other.data[i];
        }
        result
    }

    /// Matrix subtraction.
    fn sub(&self, other: &Self) -> Self {
        assert_eq!(self.rows, other.rows);
        assert_eq!(self.cols, other.cols);
        let mut result = Matrix::new(self.rows, self.cols);
        for i in 0..self.data.len() {
            result.data[i] = self.data[i] - other.data[i];
        }
        result
    }

    // --- Strassen Helper Functions ---

    /// Splits a square matrix into four equal quadrants.
    /// Assumes n is even.
    fn split(&self) -> (Self, Self, Self, Self) {
        let n = self.rows;
        let mid = n / 2;

        let mut a11 = Matrix::new(mid, mid);
        let mut a12 = Matrix::new(mid, mid);
        let mut a21 = Matrix::new(mid, mid);
        let mut a22 = Matrix::new(mid, mid);

        for i in 0..mid {
            for j in 0..mid {
                a11[(i, j)] = self[(i, j)];
                a12[(i, j)] = self[(i, j + mid)];
                a21[(i, j)] = self[(i + mid, j)];
                a22[(i, j)] = self[(i + mid, j + mid)];
            }
        }
        (a11, a12, a21, a22)
    }

    /// Joins four quadrants back into a single square matrix.
    fn join(a11: &Self, a12: &Self, a21: &Self, a22: &Self) -> Self {
        let mid = a11.rows;
        let n = mid * 2;
        let mut result = Matrix::new(n, n);

        for i in 0..mid {
            for j in 0..mid {
                result[(i, j)] = a11[(i, j)];
                result[(i, j + mid)] = a12[(i, j)];
                result[(i + mid, j)] = a21[(i, j)];
                result[(i + mid, j + mid)] = a22[(i, j)];
            }
        }
        result
    }

    /// Pads a matrix with zeros to become `new_dim x new_dim`.
    fn pad(&self, new_dim: usize) -> Self {
        let mut padded = Matrix::new(new_dim, new_dim);
        for i in 0..self.rows {
            for j in 0..self.cols {
                padded[(i, j)] = self[(i, j)];
            }
        }
        padded
    }

    /// Extracts a submatrix (un-padding).
    fn submatrix(&self, rows: usize, cols: usize) -> Self {
        let mut sub = Matrix::new(rows, cols);
        for i in 0..rows {
            for j in 0..cols {
                sub[(i, j)] = self[(i, j)];
            }
        }
        sub
    }
}

// --- Implement Index/IndexMut for easy `matrix[(r, c)]` access ---

impl<T> Index<(usize, usize)> for Matrix<T> {
    type Output = T;
    #[inline]
    fn index(&self, (r, c): (usize, usize)) -> &Self::Output {
        debug_assert!(r < self.rows);
        debug_assert!(c < self.cols);
        &self.data[r * self.cols + c]
    }
}

impl<T> IndexMut<(usize, usize)> for Matrix<T> {
    #[inline]
    fn index_mut(&mut self, (r, c): (usize, usize)) -> &mut Self::Output {
        debug_assert!(r < self.rows);
        debug_assert!(c < self.cols);
        &mut self.data[r * self.cols + c]
    }
}

// --- Strassen's Algorithm ---
const STRASSEN_THRESHOLD: usize = 64;

/// Public-facing function: handles padding and un-padding.
pub(crate) fn strassen_multiply(a: &Matrix<Num>, b: &Matrix<Num>) -> Matrix<Num> {
    // 1. Check for valid dimensions
    assert_eq!(a.cols, b.rows);

    // 2. Find the next power of 2
    let max_dim = a.rows.max(a.cols).max(b.rows).max(b.cols);
    
    let n = max_dim.next_power_of_two();

    // 3. Pad matrices
    let a_padded = a.pad(n);
    let b_padded = b.pad(n);

    // 4. Call the recursive implementation
    let c_padded = strassen_recursive(&a_padded, &b_padded);

    // 5. Un-pad the result to the final dimensions (a.rows x b.cols)
    c_padded.submatrix(a.rows, b.cols)
}

/// The core recursive Strassen's algorithm.
/// Assumes input matrices A and B are square and n x n,
/// where n is a power of 2.
fn strassen_recursive(a: &Matrix<Num>, b: &Matrix<Num>) -> Matrix<Num> {
    let n = a.rows;

    // Base case: switch to naive multiplication
    if n <= STRASSEN_THRESHOLD {
        return a.naive_multiply(b);
    }

    // 1. Split matrices into 4 quadrants
    let (a11, a12, a21, a22) = a.split();
    let (b11, b12, b21, b22) = b.split();

    // 2. Calculate the 7 products (M1-M7) recursively
    // M1 = (A11 + A22) * (B11 + B22)
    let m1 = strassen_recursive(&a11.add(&a22), &b11.add(&b22));
    
    // M2 = (A21 + A22) * B11
    let m2 = strassen_recursive(&a21.add(&a22), &b11);
    
    // M3 = A11 * (B12 - B22)
    let m3 = strassen_recursive(&a11, &b12.sub(&b22));
    
    // M4 = A22 * (B21 - B11)
    let m4 = strassen_recursive(&a22, &b21.sub(&b11));

    // M5 = (A11 + A12) * B22
    let m5 = strassen_recursive(&a11.add(&a12), &b22);
    
    // M6 = (A21 - A11) * (B11 + B12)
    let m6 = strassen_recursive(&a21.sub(&a11), &b11.add(&b12));
    
    // M7 = (A12 - A22) * (B21 + B22)
    let m7 = strassen_recursive(&a12.sub(&a22), &b21.add(&b22));

    // 3. Calculate result quadrants (C11-C22)
    // C11 = M1 + M4 - M5 + M7
    let c11 = m1.add(&m4).sub(&m5).add(&m7);
    
    // C12 = M3 + M5
    let c12 = m3.add(&m5);
    
    // C21 = M2 + M4
    let c21 = m2.add(&m4);
    
    // C22 = M1 - M2 + M3 + M6
    let c22 = m1.sub(&m2).add(&m3).add(&m6);

    // 4. Join quadrants into the final result matrix
    Matrix::join(&c11, &c12, &c21, &c22)
}

// --- Main Function ---

fn main() {
    println!("--- Test 1: 2x2 Square ---");
    let a = Matrix::from_data(2, 2, vec![1.0, 2.0, 3.0, 4.0]);
    let b = Matrix::from_data(2, 2, vec![5.0, 6.0, 7.0, 8.0]);
    
    // Expected:
    // [1*5+2*7, 1*6+2*8] = [19, 22]
    // [3*5+4*7, 3*6+4*8] = [43, 50]
    let c_naive = a.naive_multiply(&b);
    let c_strassen = strassen_multiply(&a, &b);

    println!("Naive: {:?}", c_naive.data);
    println!("Strassen: {:?}", c_strassen.data);
    assert_eq!(c_naive, c_strassen);
    println!("2x2 Test Passed!");

    println!("\n--- Test 2: 3x3 (Non-power-of-2) ---");
    let a_np = Matrix::from_data(3, 3, vec![
        1.0, 2.0, 3.0,
        4.0, 5.0, 6.0,
        7.0, 8.0, 9.0,
    ]);
    let b_np = Matrix::from_data(3, 3, vec![
        9.0, 8.0, 7.0,
        6.0, 5.0, 4.0,
        3.0, 2.0, 1.0,
    ]);
    
    // Expected:
    // [ 30,  24,  18]
    // [ 84,  69,  54]
    // [138, 114,  90]
    let c_np_naive = a_np.naive_multiply(&b_np);
    let c_np_strassen = strassen_multiply(&a_np, &b_np);
    
    println!("Naive: {:?}", c_np_naive.data);
    println!("Strassen: {:?}", c_np_strassen.data);
    assert_eq!(c_np_naive, c_np_strassen);
    println!("3x3 Test Passed!");

    println!("\n--- Test 3: 2x3 * 3x2 (Non-square) ---");
    let a_ns = Matrix::from_data(2, 3, vec![
        1.0, 2.0, 3.0,
        4.0, 5.0, 6.0,
    ]);
    let b_ns = Matrix::from_data(3, 2, vec![
        7.0, 8.0,
        9.0, 10.0,
        11.0, 12.0,
    ]);

    // Expected:
    // [1*7+2*9+3*11, 1*8+2*10+3*12] = [ 58,  64]
    // [4*7+5*9+6*11, 4*8+5*10+6*12] = [139, 154]
    let c_ns_naive = a_ns.naive_multiply(&b_ns);
    let c_ns_strassen = strassen_multiply(&a_ns, &b_ns);

    println!("Naive: {:?}", c_ns_naive.data);
    println!("Strassen: {:?}", c_ns_strassen.data);
    assert_eq!(c_ns_naive, c_ns_strassen);
    println!("2x3 * 3x2 Test Passed!");
}