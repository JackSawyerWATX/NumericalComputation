# Advanced Numerical Computation Suite

A comprehensive Python library for advanced numerical computations, optimization, statistical analysis, and mathematical modeling.

## Features

### 🔧 **Optimization Methods**
- **Gradient Descent with Momentum**: Adaptive learning rate optimization
- **Simulated Annealing**: Global optimization for complex landscapes
- **Newton-Raphson Systems**: Solving nonlinear equation systems

### 📊 **Statistical Analysis**
- **Bootstrap Confidence Intervals**: Non-parametric statistical inference
- **Kernel Density Estimation**: Smooth probability density estimation
- **Advanced Statistical Methods**: Comprehensive data analysis tools

### 🧮 **Linear Algebra**
- **QR Decomposition**: Gram-Schmidt orthogonalization
- **LU Decomposition**: Matrix factorization with pivoting
- **Power Method**: Eigenvalue computation for large matrices
- **Advanced Matrix Operations**: Comprehensive linear algebra toolkit

### ∫ **Numerical Integration**
- **Adaptive Simpson's Rule**: High-precision integration with error control
- **Monte Carlo Integration**: Multidimensional integration with error estimation
- **Advanced Quadrature**: Multiple integration algorithms

### 🔢 **Differential Equations**
- **Runge-Kutta Methods**: 4th-order ODE solver for complex systems
- **Finite Difference PDE**: Heat equation and other PDE solvers
- **Lorenz System**: Chaotic dynamical system integration

### 📈 **Advanced Mathematical Methods**
- **Partial Differential Equations**: Heat diffusion modeling
- **Nonlinear Systems**: Root finding and system solving
- **Numerical Analysis**: Comprehensive mathematical toolkit

## Installation

```bash
pip install -r requirements.txt
```

### Requirements
- `numpy>=1.21.0`
- `scipy>=1.7.0`
- `matplotlib>=3.5.0`

## Usage

### Basic Usage

```python
from numComp import NumericalComputationSuite

# Initialize the suite
suite = NumericalComputationSuite()

# Optimization example
def rosenbrock(x):
    return 100 * (x[1] - x[0]**2)**2 + (1 - x[0])**2

def rosenbrock_grad(x):
    return np.array([
        -400 * x[0] * (x[1] - x[0]**2) - 2 * (1 - x[0]),
        200 * (x[1] - x[0]**2)
    ])

result, history = suite.gradient_descent(rosenbrock, rosenbrock_grad, 
                                       np.array([-1.0, 1.0]))
```

### Statistical Analysis

```python
# Bootstrap confidence intervals
data = np.random.normal(5, 2, 1000)
ci_lower, ci_upper = suite.bootstrap_confidence_interval(data, np.mean)

# Kernel density estimation
kde = suite.kernel_density_estimation(data)
density_at_5 = kde(5.0)
```

### Linear Algebra

```python
# QR decomposition
A = np.random.randn(5, 4)
Q, R = suite.qr_decomposition(A)

# Power method for eigenvalues
eigenval, eigenvec = suite.power_method(A @ A.T)
```

### Differential Equations

```python
# Lorenz system
def lorenz(t, y):
    sigma, rho, beta = 10, 28, 8/3
    return np.array([
        sigma * (y[1] - y[0]),
        y[0] * (rho - y[2]) - y[1],
        y[0] * y[1] - beta * y[2]
    ])

y0 = np.array([1.0, 1.0, 1.0])
t, y = suite.runge_kutta_4(lorenz, y0, (0, 20), h=0.01)
```

## Complete Demo

Run the comprehensive demonstration:

```bash
python numComp.py
```

This will showcase:
1. **Enhanced Matrix Operations** - Advanced linear algebra
2. **QR Decomposition** - Matrix factorization
3. **Optimization Methods** - Gradient descent and simulated annealing
4. **Numerical Integration** - Multiple integration techniques
5. **Statistical Analysis** - Bootstrap and KDE
6. **Differential Equations** - Lorenz system integration
7. **Partial Differential Equations** - Heat equation solving
8. **Performance Analysis** - Computational benchmarking

## Visualization

Generate comprehensive visualizations:

```bash
python visualizations.py
```

Creates a 12-panel visualization showing:
- Optimization convergence
- Function landscapes
- Statistical distributions
- Chaotic attractors
- PDE solutions
- Integration accuracy
- And much more!

## Mathematical Methods Implemented

### Optimization Algorithms
- **Gradient Descent**: First-order optimization with momentum
- **Simulated Annealing**: Probabilistic global optimization
- **Newton-Raphson**: Second-order root finding

### Integration Techniques
- **Adaptive Simpson**: Recursive quadrature with error control
- **Monte Carlo**: Stochastic integration for high dimensions

### Linear Algebra Methods
- **Gram-Schmidt QR**: Orthogonal matrix factorization
- **Power Iteration**: Dominant eigenvalue computation
- **LU with Pivoting**: Gaussian elimination with stability

### Differential Equations
- **RK4**: Fourth-order Runge-Kutta integration
- **Finite Differences**: PDE discretization methods

### Statistical Methods
- **Bootstrap Resampling**: Non-parametric inference
- **Kernel Density**: Smooth density estimation

## Performance Characteristics

- **Optimized NumPy**: Vectorized operations for speed
- **Adaptive Algorithms**: Self-adjusting parameters
- **Error Control**: Built-in convergence criteria
- **Stability Checks**: Numerical stability validation

## Examples and Applications

### Financial Modeling
```python
# Black-Scholes PDE solving
# Portfolio optimization
# Risk analysis with Monte Carlo
```

### Scientific Computing
```python
# Climate modeling (heat equations)
# Population dynamics (ODEs)
# Quantum mechanics (eigenvalue problems)
```

### Machine Learning
```python
# Gradient-based optimization
# Statistical inference
# Dimensionality reduction
```

## Advanced Configuration

```python
# Customize tolerance and iterations
suite = NumericalComputationSuite()
suite.tolerance = 1e-12
suite.max_iterations = 5000
```

## Contributing

This suite demonstrates advanced numerical methods implementation in Python. Each method includes:
- **Mathematical documentation**
- **Algorithmic implementation**
- **Error handling**
- **Performance optimization**

## License

Educational and research use. Demonstrates comprehensive numerical computing capabilities.

---

### I love you all! Happy Coding!