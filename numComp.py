import numpy as np
import matplotlib.pyplot as plt
from scipy import optimize, integrate, linalg, stats
from scipy.interpolate import interp1d, CubicSpline
import time
from typing import Callable, Tuple, List, Optional
import warnings

class NumericalComputationSuite:
    """
    Advanced numerical computation suite with optimization, integration,
    linear algebra, statistical analysis, and numerical methods.
    """
    
    def __init__(self):
        self.tolerance = 1e-8
        self.max_iterations = 1000
        
    # ==================== OPTIMIZATION METHODS ====================
    
    def gradient_descent(self, func: Callable, grad_func: Callable, 
                        x0: np.ndarray, learning_rate: float = 0.01, 
                        max_iter: int = 1000) -> Tuple[np.ndarray, List[float]]:
        """
        Gradient descent optimization with momentum and adaptive learning rate.
        """
        x = x0.copy()
        history = []
        velocity = np.zeros_like(x)
        beta = 0.9  # Momentum parameter
        
        for i in range(max_iter):
            grad = grad_func(x)
            velocity = beta * velocity + (1 - beta) * grad
            x = x - learning_rate * velocity
            
            current_loss = func(x)
            history.append(current_loss)
            
            # Adaptive learning rate
            if i > 10 and history[-1] > history[-2]:
                learning_rate *= 0.95
            
            if np.linalg.norm(grad) < self.tolerance:
                break
                
        return x, history
    
    def simulated_annealing(self, func: Callable, bounds: List[Tuple[float, float]], 
                          initial_temp: float = 100.0, cooling_rate: float = 0.95,
                          max_iter: int = 1000) -> Tuple[np.ndarray, float]:
        """
        Simulated annealing global optimization algorithm.
        """
        # Initialize random solution within bounds
        x_current = np.array([np.random.uniform(low, high) for low, high in bounds])
        f_current = func(x_current)
        
        x_best = x_current.copy()
        f_best = f_current
        
        temp = initial_temp
        
        for i in range(max_iter):
            # Generate neighbor solution
            x_new = x_current + np.random.normal(0, temp/initial_temp, len(x_current))
            
            # Ensure bounds
            for j, (low, high) in enumerate(bounds):
                x_new[j] = np.clip(x_new[j], low, high)
            
            f_new = func(x_new)
            
            # Accept or reject
            delta = f_new - f_current
            if delta < 0 or np.random.random() < np.exp(-delta / temp):
                x_current = x_new
                f_current = f_new
                
                if f_new < f_best:
                    x_best = x_new.copy()
                    f_best = f_new
            
            temp *= cooling_rate
            
        return x_best, f_best
    
    # ==================== NUMERICAL INTEGRATION ====================
    
    def adaptive_simpson(self, func: Callable, a: float, b: float, 
                        tolerance: float = 1e-10) -> float:
        """
        Adaptive Simpson's rule for numerical integration.
        """
        def simpson_rule(f, x0, x2):
            x1 = (x0 + x2) / 2
            return (x2 - x0) / 6 * (f(x0) + 4*f(x1) + f(x2))
        
        def adaptive_simpson_recursive(f, a, b, tolerance, whole):
            c = (a + b) / 2
            left = simpson_rule(f, a, c)
            right = simpson_rule(f, c, b)
            
            if abs(left + right - whole) <= 15 * tolerance:
                return left + right + (left + right - whole) / 15
            
            return (self.adaptive_simpson_recursive(f, a, c, tolerance/2, left) + 
                    self.adaptive_simpson_recursive(f, c, b, tolerance/2, right))
        
        self.adaptive_simpson_recursive = adaptive_simpson_recursive
        whole = simpson_rule(func, a, b)
        return adaptive_simpson_recursive(func, a, b, tolerance, whole)
    
    def monte_carlo_integration(self, func: Callable, bounds: List[Tuple[float, float]], 
                              n_samples: int = 100000) -> Tuple[float, float]:
        """
        Monte Carlo integration with error estimation.
        """
        samples = []
        for low, high in bounds:
            samples.append(np.random.uniform(low, high, n_samples))
        
        samples = np.array(samples).T
        
        if len(bounds) == 1:
            values = func(samples[:, 0])
        else:
            values = np.array([func(sample) for sample in samples])
        
        volume = np.prod([high - low for low, high in bounds])
        integral = volume * np.mean(values)
        error = volume * np.std(values) / np.sqrt(n_samples)
        
        return integral, error
    
    # ==================== LINEAR ALGEBRA METHODS ====================
    
    def qr_decomposition(self, A: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        QR decomposition using Gram-Schmidt process.
        """
        m, n = A.shape
        Q = np.zeros((m, n))
        R = np.zeros((n, n))
        
        for j in range(n):
            v = A[:, j]
            
            for i in range(j):
                R[i, j] = np.dot(Q[:, i], A[:, j])
                v = v - R[i, j] * Q[:, i]
            
            R[j, j] = np.linalg.norm(v)
            Q[:, j] = v / R[j, j]
        
        return Q, R
    
    def power_method(self, A: np.ndarray, max_iter: int = 1000) -> Tuple[float, np.ndarray]:
        """
        Power method for finding dominant eigenvalue and eigenvector.
        """
        n = A.shape[0]
        x = np.random.random(n)
        x = x / np.linalg.norm(x)
        
        for i in range(max_iter):
            y = A @ x
            eigenvalue = x @ y
            x_new = y / np.linalg.norm(y)
            
            if np.linalg.norm(x_new - x) < self.tolerance:
                break
                
            x = x_new
        
        return eigenvalue, x
    
    def lu_decomposition(self, A: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        LU decomposition with partial pivoting.
        """
        n = A.shape[0]
        P = np.eye(n)
        L = np.zeros((n, n))
        U = A.copy().astype(float)
        
        for i in range(n):
            # Partial pivoting
            max_row = i + np.argmax(np.abs(U[i:, i]))
            if max_row != i:
                U[[i, max_row]] = U[[max_row, i]]
                P[[i, max_row]] = P[[max_row, i]]
                if i > 0:
                    L[[i, max_row], :i] = L[[max_row, i], :i]
            
            L[i, i] = 1.0
            
            for j in range(i + 1, n):
                L[j, i] = U[j, i] / U[i, i]
                U[j, i:] -= L[j, i] * U[i, i:]
        
        return P, L, U
    
    # ==================== STATISTICAL ANALYSIS ====================
    
    def bootstrap_confidence_interval(self, data: np.ndarray, statistic: Callable,
                                    confidence: float = 0.95, 
                                    n_bootstrap: int = 10000) -> Tuple[float, float]:
        """
        Bootstrap confidence interval for any statistic.
        """
        bootstrap_stats = []
        n = len(data)
        
        for _ in range(n_bootstrap):
            bootstrap_sample = np.random.choice(data, size=n, replace=True)
            bootstrap_stats.append(statistic(bootstrap_sample))
        
        bootstrap_stats = np.array(bootstrap_stats)
        alpha = 1 - confidence
        lower = np.percentile(bootstrap_stats, 100 * alpha / 2)
        upper = np.percentile(bootstrap_stats, 100 * (1 - alpha / 2))
        
        return lower, upper
    
    def kernel_density_estimation(self, data: np.ndarray, bandwidth: Optional[float] = None,
                                kernel: str = 'gaussian') -> Callable:
        """
        Kernel density estimation with automatic bandwidth selection.
        """
        if bandwidth is None:
            # Silverman's rule of thumb
            n = len(data)
            std = np.std(data)
            bandwidth = 1.06 * std * (n ** (-1/5))
        
        def kde(x):
            if kernel == 'gaussian':
                return np.mean(np.exp(-0.5 * ((x - data) / bandwidth) ** 2) / 
                              (bandwidth * np.sqrt(2 * np.pi)))
            elif kernel == 'epanechnikov':
                u = (x - data) / bandwidth
                mask = np.abs(u) <= 1
                return np.mean(0.75 * (1 - u**2) * mask) / bandwidth
            else:
                raise ValueError("Unsupported kernel type")
        
        return kde
    
    # ==================== NUMERICAL METHODS ====================
    
    def newton_raphson_system(self, func: Callable, jacobian: Callable, 
                             x0: np.ndarray, max_iter: int = 100) -> np.ndarray:
        """
        Newton-Raphson method for solving systems of nonlinear equations.
        """
        x = x0.copy()
        
        for i in range(max_iter):
            f_val = func(x)
            j_val = jacobian(x)
            
            try:
                delta_x = np.linalg.solve(j_val, -f_val)
            except np.linalg.LinAlgError:
                warnings.warn("Jacobian is singular, using pseudo-inverse")
                delta_x = -np.linalg.pinv(j_val) @ f_val
            
            x = x + delta_x
            
            if np.linalg.norm(delta_x) < self.tolerance:
                break
        
        return x
    
    def runge_kutta_4(self, func: Callable, y0: np.ndarray, t_span: Tuple[float, float],
                     h: float = 0.01) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fourth-order Runge-Kutta method for ODEs.
        """
        t0, tf = t_span
        t = np.arange(t0, tf + h, h)
        y = np.zeros((len(t), len(y0)))
        y[0] = y0
        
        for i in range(len(t) - 1):
            k1 = h * func(t[i], y[i])
            k2 = h * func(t[i] + h/2, y[i] + k1/2)
            k3 = h * func(t[i] + h/2, y[i] + k2/2)
            k4 = h * func(t[i] + h, y[i] + k3)
            
            y[i + 1] = y[i] + (k1 + 2*k2 + 2*k3 + k4) / 6
        
        return t, y
    
    def finite_difference_pde(self, u_init: np.ndarray, dx: float, dt: float,
                             alpha: float, t_final: float) -> np.ndarray:
        """
        Finite difference method for heat equation (1D).
        """
        nx = len(u_init)
        nt = int(t_final / dt) + 1
        r = alpha * dt / (dx ** 2)
        
        if r > 0.5:
            warnings.warn("Stability condition violated: r > 0.5")
        
        u = np.zeros((nt, nx))
        u[0] = u_init
        
        for n in range(nt - 1):
            for i in range(1, nx - 1):
                u[n + 1, i] = u[n, i] + r * (u[n, i + 1] - 2*u[n, i] + u[n, i - 1])
            
            # Boundary conditions (Neumann - zero derivative)
            u[n + 1, 0] = u[n + 1, 1]
            u[n + 1, -1] = u[n + 1, -2]
        
        return u

# ==================== DEMONSTRATION AND TESTING ====================

def comprehensive_demo():
    """
    Comprehensive demonstration of all numerical methods.
    """
    print("=== ADVANCED NUMERICAL COMPUTATION SUITE DEMO ===\n")
    
    suite = NumericalComputationSuite()
    
    # Original simple operations (enhanced)
    print("1. ENHANCED MATRIX OPERATIONS")
    x = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    print(f"Original matrix:\n{x}")
    print(f"Column means: {np.mean(x, axis=0)}")
    print(f"Matrix multiplication (x @ x.T):\n{x @ x.T}")
    
    # Eigenvalue analysis
    eigenvals, eigenvecs = suite.power_method(x @ x.T)
    print(f"Dominant eigenvalue: {eigenvals:.4f}")
    print(f"Corresponding eigenvector: {eigenvecs}\n")
    
    # QR Decomposition
    print("2. QR DECOMPOSITION")
    Q, R = suite.qr_decomposition(x.astype(float))
    print(f"Q matrix:\n{Q}")
    print(f"R matrix:\n{R}")
    print(f"Reconstruction error: {np.linalg.norm(Q @ R - x):.2e}\n")
    
    # Optimization
    print("3. OPTIMIZATION METHODS")
    
    # Define Rosenbrock function
    def rosenbrock(x):
        return 100 * (x[1] - x[0]**2)**2 + (1 - x[0])**2
    
    def rosenbrock_grad(x):
        return np.array([
            -400 * x[0] * (x[1] - x[0]**2) - 2 * (1 - x[0]),
            200 * (x[1] - x[0]**2)
        ])
    
    x0 = np.array([-1.0, 1.0])
    result, history = suite.gradient_descent(rosenbrock, rosenbrock_grad, x0)
    print(f"Gradient descent result: {result}")
    print(f"Function value: {rosenbrock(result):.6f}")
    
    # Simulated annealing
    bounds = [(-2, 2), (-2, 2)]
    sa_result, sa_value = suite.simulated_annealing(rosenbrock, bounds)
    print(f"Simulated annealing result: {sa_result}")
    print(f"Function value: {sa_value:.6f}\n")
    
    # Integration
    print("4. NUMERICAL INTEGRATION")
    
    def integrand(x):
        return np.exp(-x**2) * np.cos(x)
    
    adaptive_result = suite.adaptive_simpson(integrand, 0, 2)
    mc_result, mc_error = suite.monte_carlo_integration(integrand, [(0, 2)], 50000)
    
    print(f"Adaptive Simpson: {adaptive_result:.6f}")
    print(f"Monte Carlo: {mc_result:.6f} ± {mc_error:.6f}\n")
    
    # Statistical analysis
    print("5. STATISTICAL ANALYSIS")
    
    # Generate sample data
    np.random.seed(42)
    data = np.random.normal(5, 2, 1000)
    
    # Bootstrap confidence interval for mean
    ci_lower, ci_upper = suite.bootstrap_confidence_interval(data, np.mean)
    print(f"95% CI for mean: [{ci_lower:.4f}, {ci_upper:.4f}]")
    
    # Kernel density estimation
    kde = suite.kernel_density_estimation(data)
    print(f"KDE at x=5: {kde(5.0):.6f}\n")
    
    # Differential equations
    print("6. DIFFERENTIAL EQUATIONS")
    
    # Lorenz system
    def lorenz(t, y):
        sigma, rho, beta = 10, 28, 8/3
        return np.array([
            sigma * (y[1] - y[0]),
            y[0] * (rho - y[2]) - y[1],
            y[0] * y[1] - beta * y[2]
        ])
    
    y0 = np.array([1.0, 1.0, 1.0])
    t, y = suite.runge_kutta_4(lorenz, y0, (0, 2), h=0.001)
    
    print(f"Lorenz system integration completed")
    print(f"Final state: [{y[-1, 0]:.4f}, {y[-1, 1]:.4f}, {y[-1, 2]:.4f}]")
    
    # Heat equation
    print("\n7. PARTIAL DIFFERENTIAL EQUATIONS")
    
    # Initial condition: Gaussian pulse
    x_grid = np.linspace(0, 10, 100)
    u_init = np.exp(-(x_grid - 5)**2)
    
    dx = x_grid[1] - x_grid[0]
    dt = 0.001
    alpha = 0.1  # Thermal diffusivity
    
    u_solution = suite.finite_difference_pde(u_init, dx, dt, alpha, 1.0)
    
    print(f"Heat equation solved")
    print(f"Initial max temperature: {np.max(u_init):.4f}")
    print(f"Final max temperature: {np.max(u_solution[-1]):.4f}")
    
    # Performance timing
    print("\n8. PERFORMANCE ANALYSIS")
    
    def benchmark_operation():
        large_matrix = np.random.random((1000, 1000))
        return np.linalg.eigvals(large_matrix)
    
    start_time = time.time()
    eigenvalues = benchmark_operation()
    end_time = time.time()
    
    print(f"Eigenvalue computation (1000x1000 matrix): {end_time - start_time:.4f} seconds")
    print(f"Largest eigenvalue magnitude: {np.max(np.abs(eigenvalues)):.4f}")

# Run the comprehensive demonstration
if __name__ == "__main__":
    comprehensive_demo()