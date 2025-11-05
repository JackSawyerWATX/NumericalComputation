import numpy as np
import matplotlib.pyplot as plt
from numComp import NumericalComputationSuite

def create_visualizations():
    """
    Create comprehensive visualizations of numerical computation results.
    """
    suite = NumericalComputationSuite()
    
    # Create figure with subplots
    fig = plt.figure(figsize=(20, 16))
    
    # 1. Optimization convergence
    plt.subplot(3, 4, 1)
    
    def rosenbrock(x):
        return 100 * (x[1] - x[0]**2)**2 + (1 - x[0])**2
    
    def rosenbrock_grad(x):
        return np.array([
            -400 * x[0] * (x[1] - x[0]**2) - 2 * (1 - x[0]),
            200 * (x[1] - x[0]**2)
        ])
    
    x0 = np.array([-1.0, 1.0])
    result, history = suite.gradient_descent(rosenbrock, rosenbrock_grad, x0, max_iter=200)
    
    plt.plot(history)
    plt.title('Gradient Descent Convergence')
    plt.xlabel('Iteration')
    plt.ylabel('Function Value')
    plt.yscale('log')
    plt.grid(True)
    
    # 2. Rosenbrock function contour with optimization path
    plt.subplot(3, 4, 2)
    
    x = np.linspace(-2, 2, 100)
    y = np.linspace(-1, 3, 100)
    X, Y = np.meshgrid(x, y)
    Z = 100 * (Y - X**2)**2 + (1 - X)**2
    
    plt.contour(X, Y, Z, levels=np.logspace(0, 3, 20))
    plt.plot(1, 1, 'r*', markersize=15, label='Global minimum')
    plt.plot(result[0], result[1], 'go', markersize=10, label='GD result')
    plt.title('Rosenbrock Function')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend()
    plt.colorbar()
    
    # 3. Integration comparison
    plt.subplot(3, 4, 3)
    
    x_vals = np.linspace(0, 3, 1000)
    integrand_vals = np.exp(-x_vals**2) * np.cos(x_vals)
    
    plt.plot(x_vals, integrand_vals, 'b-', linewidth=2)
    plt.fill_between(x_vals, 0, integrand_vals, alpha=0.3)
    plt.title('Integrand: $e^{-x^2}\cos(x)$')
    plt.xlabel('x')
    plt.ylabel('f(x)')
    plt.grid(True)
    
    # 4. Statistical distributions
    plt.subplot(3, 4, 4)
    
    np.random.seed(42)
    data = np.random.normal(5, 2, 1000)
    
    # Histogram
    plt.hist(data, bins=50, density=True, alpha=0.7, color='skyblue', label='Histogram')
    
    # KDE
    kde = suite.kernel_density_estimation(data)
    x_kde = np.linspace(data.min(), data.max(), 200)
    kde_vals = [kde(x) for x in x_kde]
    plt.plot(x_kde, kde_vals, 'r-', linewidth=2, label='KDE')
    
    plt.title('Data Distribution with KDE')
    plt.xlabel('Value')
    plt.ylabel('Density')
    plt.legend()
    plt.grid(True)
    
    # 5. Lorenz attractor
    plt.subplot(3, 4, 5)
    
    def lorenz(t, y):
        sigma, rho, beta = 10, 28, 8/3
        return np.array([
            sigma * (y[1] - y[0]),
            y[0] * (rho - y[2]) - y[1],
            y[0] * y[1] - beta * y[2]
        ])
    
    y0 = np.array([1.0, 1.0, 1.0])
    t, y = suite.runge_kutta_4(lorenz, y0, (0, 20), h=0.01)
    
    plt.plot(y[:, 0], y[:, 1], 'b-', alpha=0.7, linewidth=0.8)
    plt.title('Lorenz Attractor (x-y plane)')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.grid(True)
    
    # 6. 3D Lorenz attractor
    ax = plt.subplot(3, 4, 6, projection='3d')
    ax.plot(y[::10, 0], y[::10, 1], y[::10, 2], 'b-', alpha=0.7, linewidth=0.5)
    ax.set_title('Lorenz Attractor (3D)')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('z')
    
    # 7. Heat equation evolution
    plt.subplot(3, 4, 7)
    
    x_grid = np.linspace(0, 10, 100)
    u_init = np.exp(-(x_grid - 5)**2)
    
    dx = x_grid[1] - x_grid[0]
    dt = 0.001
    alpha = 0.1
    
    u_solution = suite.finite_difference_pde(u_init, dx, dt, alpha, 2.0)
    
    # Plot evolution at different times
    times = [0, len(u_solution)//4, len(u_solution)//2, len(u_solution)-1]
    colors = ['red', 'orange', 'blue', 'green']
    
    for i, (time_idx, color) in enumerate(zip(times, colors)):
        plt.plot(x_grid, u_solution[time_idx], color=color, 
                label=f't = {time_idx * dt:.2f}', linewidth=2)
    
    plt.title('Heat Equation Evolution')
    plt.xlabel('Position')
    plt.ylabel('Temperature')
    plt.legend()
    plt.grid(True)
    
    # 8. Eigenvalue distribution
    plt.subplot(3, 4, 8)
    
    # Generate random matrix and compute eigenvalues
    np.random.seed(123)
    matrix_size = 100
    A = np.random.randn(matrix_size, matrix_size)
    eigenvals = np.linalg.eigvals(A)
    
    plt.scatter(eigenvals.real, eigenvals.imag, alpha=0.6, s=20)
    circle = plt.Circle((0, 0), np.sqrt(matrix_size), fill=False, color='red', linestyle='--')
    plt.gca().add_patch(circle)
    plt.title('Eigenvalue Distribution\n(Circular Law)')
    plt.xlabel('Real Part')
    plt.ylabel('Imaginary Part')
    plt.axis('equal')
    plt.grid(True)
    
    # 9. Monte Carlo integration visualization
    plt.subplot(3, 4, 9)
    
    def integrand_2d(x, y):
        return np.exp(-(x**2 + y**2)) * np.cos(x) * np.sin(y)
    
    # Generate random points
    np.random.seed(456)
    n_points = 5000
    x_rand = np.random.uniform(-2, 2, n_points)
    y_rand = np.random.uniform(-2, 2, n_points)
    z_rand = integrand_2d(x_rand, y_rand)
    
    # Color points by function value
    scatter = plt.scatter(x_rand, y_rand, c=z_rand, s=1, alpha=0.6, cmap='viridis')
    plt.colorbar(scatter)
    plt.title('Monte Carlo Integration\n2D Function Sampling')
    plt.xlabel('x')
    plt.ylabel('y')
    
    # 10. QR decomposition visualization
    plt.subplot(3, 4, 10)
    
    # Create a matrix and its QR decomposition
    A = np.random.randn(5, 4)
    Q, R = suite.qr_decomposition(A)
    
    # Plot matrix structure
    matrices = [A, Q, R, Q @ R]
    titles = ['Original A', 'Q (Orthogonal)', 'R (Upper Triangular)', 'Q×R (Reconstruction)']
    
    im = plt.imshow(A, cmap='RdBu', interpolation='nearest')
    plt.title('Original Matrix A')
    plt.colorbar(im)
    
    # 11. Bootstrap confidence intervals
    plt.subplot(3, 4, 11)
    
    # Different sample sizes
    sample_sizes = [10, 30, 100, 300, 1000]
    means_cis = []
    
    for n in sample_sizes:
        sample_data = np.random.normal(5, 2, n)
        ci_lower, ci_upper = suite.bootstrap_confidence_interval(sample_data, np.mean)
        means_cis.append((np.mean(sample_data), ci_lower, ci_upper))
    
    means = [m[0] for m in means_cis]
    ci_lowers = [m[1] for m in means_cis]
    ci_uppers = [m[2] for m in means_cis]
    
    plt.errorbar(sample_sizes, means, 
                yerr=[np.array(means) - np.array(ci_lowers), 
                      np.array(ci_uppers) - np.array(means)], 
                fmt='o-', capsize=5)
    plt.axhline(y=5, color='red', linestyle='--', label='True mean')
    plt.title('Bootstrap CI vs Sample Size')
    plt.xlabel('Sample Size')
    plt.ylabel('Mean Estimate')
    plt.legend()
    plt.grid(True)
    
    # 12. Numerical integration accuracy
    plt.subplot(3, 4, 12)
    
    def simple_integrand(x):
        return x**3 + 2*x**2 + x + 1
    
    # True integral value
    def true_integral(a, b):
        return (b**4/4 + 2*b**3/3 + b**2/2 + b) - (a**4/4 + 2*a**3/3 + a**2/2 + a)
    
    a, b = 0, 2
    true_value = true_integral(a, b)
    
    # Different numbers of Monte Carlo samples
    mc_samples = np.logspace(2, 5, 20).astype(int)
    mc_errors = []
    
    for n_samples in mc_samples:
        mc_result, _ = suite.monte_carlo_integration(simple_integrand, [(a, b)], n_samples)
        error = abs(mc_result - true_value)
        mc_errors.append(error)
    
    plt.loglog(mc_samples, mc_errors, 'bo-', label='Monte Carlo')
    plt.loglog(mc_samples, 1/np.sqrt(mc_samples), 'r--', label='1/√n theoretical')
    plt.title('Integration Error vs Sample Size')
    plt.xlabel('Number of Samples')
    plt.ylabel('Absolute Error')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('numerical_computations_visualization.png', dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    create_visualizations()
    print("Visualizations created and saved as 'numerical_computations_visualization.png'")