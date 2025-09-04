import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm


def solve_steady_conduction_case2(
    L=1.0,
    k=10.0,
    T_left=100,
    T_top=500,
    T_fluid=100,
    h=10.0,
    n=50,
    max_iter=10000,
    tolerance=1e-6,
):
    """
    Solve steady-state heat conduction for a rectangular plate using finite difference method.

    Case 2: Left face at 100°C, top face at 500°C
           Bottom and right faces exposed to fluid at 100°C with h = 10 W/m²-K

    Parameters:
    L : float - plate dimension (square plate of LxL) in meters
    k : float - thermal conductivity in W/m-K
    T_left : float - temperature of left face in °C
    T_top : float - temperature of top face in °C
    T_fluid : float - fluid temperature for convective boundary in °C
    h : float - convective heat transfer coefficient in W/m²-K
    n : int - number of grid points in each direction
    max_iter : int - maximum number of iterations
    tolerance : float - convergence tolerance

    Returns:
    T : 2D numpy array - temperature distribution in the plate
    """
    # Grid spacing
    dx = L / (n - 1)
    dy = L / (n - 1)

    # Biot number for convection boundaries
    Bi = h * dx / k

    # Initialize temperature array (n x n grid)
    T = np.ones((n, n)) * ((T_left + T_top) / 2)

    # Set boundary conditions
    # Left boundary (Dirichlet: T = 100°C)
    T[0:n, 0] = T_left

    # Top boundary (Dirichlet: T = 500°C)
    T[0, 0:n] = T_top

    # Fix the corner to satisfy both boundary conditions
    T[0, 0] = (T_left + T_top) / 2

    # Iteration counter
    iter_count = 0

    # Convergence flag
    converged = False

    # Gauss-Seidel iteration
    for iter_count in range(max_iter):
        max_diff = 0.0

        # Update interior nodes using Gauss-Seidel method
        for i in range(1, n - 1):
            for j in range(1, n - 1):
                T_old = T[i, j]

                # Standard finite difference equation for interior nodes
                T[i, j] = 0.25 * (T[i + 1, j] + T[i - 1, j] + T[i, j + 1] + T[i, j - 1])

                # Update maximum difference
                diff = abs(T[i, j] - T_old)
                if diff > max_diff:
                    max_diff = diff

        # Update right boundary (Convective: Robin boundary condition)
        j = n - 1
        for i in range(1, n - 1):
            T_old = T[i, j]

            # Finite difference with convection: k∂T/∂x = h(T - T_fluid)
            # Discretized: (T_i,j - T_i,j-1)/dx = (h/k)(T_i,j - T_fluid)
            # Rearranged: T_i,j = (T_i,j-1 + Bi*T_fluid) / (1 + Bi)
            T[i, j] = (T[i, j - 1] + Bi * T_fluid) / (1 + Bi)

            diff = abs(T[i, j] - T_old)
            if diff > max_diff:
                max_diff = diff

        # Update bottom boundary (Convective: Robin boundary condition)
        i = n - 1
        for j in range(1, n - 1):
            T_old = T[i, j]

            # Finite difference with convection: k∂T/∂y = h(T - T_fluid)
            # Discretized: (T_i,j - T_i-1,j)/dy = (h/k)(T_i,j - T_fluid)
            # Rearranged: T_i,j = (T_i-1,j + Bi*T_fluid) / (1 + Bi)
            T[i, j] = (T[i - 1, j] + Bi * T_fluid) / (1 + Bi)

            diff = abs(T[i, j] - T_old)
            if diff > max_diff:
                max_diff = diff

        # Update bottom-right corner (special case with two convective boundaries)
        i, j = n - 1, n - 1
        T_old = T[i, j]

        # Average of the two adjacent nodes with double convection effect
        T[i, j] = (T[i - 1, j] + T[i, j - 1] + 2 * Bi * T_fluid) / (2 * (1 + Bi))

        diff = abs(T[i, j] - T_old)
        if diff > max_diff:
            max_diff = diff

        # Check for convergence
        if max_diff < tolerance:
            converged = True
            break

    print(
        f"Solution {'converged' if converged else 'did not converge'} after {iter_count+1} iterations."
    )
    print(f"Maximum temperature difference in last iteration: {max_diff:.8e}")

    return T


def plot_results(T, L=1.0):
    """
    Plot the temperature distribution and isothermal contours.

    Parameters:
    T : 2D numpy array - temperature distribution
    L : float - plate dimension
    """
    n = T.shape[0]
    x = np.linspace(0, L, n)
    y = np.linspace(0, L, n)
    X, Y = np.meshgrid(x, y)

    # Create a figure with two subplots
    fig = plt.figure(figsize=(16, 7))

    # Contour plot
    ax2 = fig.add_subplot(122)
    # Flip the array along the y-axis to get correct orientation
    contour = ax2.contourf(X, Y, np.flipud(T), 20, cmap=cm.jet)
    ax2.set_xlabel("X (m)")
    ax2.set_ylabel("Y (m)")
    ax2.set_title("Isothermal Contours")
    fig.colorbar(contour, ax=ax2, label="Temperature (°C)")

    # Add contour lines with labels
    contour_lines = ax2.contour(X, Y, np.flipud(T), 10, colors="black", linewidths=0.5)
    ax2.clabel(contour_lines, inline=True, fontsize=8, fmt="%1.1f")

    plt.tight_layout()
    plt.savefig("heat_conduction_results_case2.png", dpi=300, bbox_inches="tight")
    plt.show()

    return fig


def print_selected_nodes(T, n=50):
    """
    Print temperature values at selected nodes for comparison with book values.
    Coordinates match the orientation used in plotting with indexing='ij'.

    Parameters:
    T : 2D numpy array - temperature distribution
    n : int - grid size
    """
    # Define indices for selected points (e.g., at 0.25, 0.5, 0.75 of plate length)
    indices = [int(n * 0.25), int(n * 0.5), int(n * 0.75)]

    print("\nTemperature at selected nodes:")
    print("-" * 50)
    print(f"{'X (m)':<10}{'Y (m)':<10}{'Temperature (°C)':<20}")
    print("-" * 50)

    # When using indexing='ij', the first index (i) corresponds to rows (y)
    # and the second index (j) corresponds to columns (x)
    for j in indices:  # j varies with x
        x = j * (1.0 / (n - 1))
        for i in indices:  # i varies with y
            y = i * (1.0 / (n - 1))
            print(f"{x:<10.3f}{(1-y):<10.3f}{T[i, j]:<20.3f}")

    # Also print the corner and center values
    print("\nCorner and center values:")
    print("-" * 50)
    print(f"Top-left: {T[0, 0]:.3f}°C")
    print(f"Top-right: {T[0, -1]:.3f}°C")
    print(f"Bottom-left: {T[-1, 0]:.3f}°C")
    print(f"Bottom-right: {T[-1, -1]:.3f}°C")
    print(f"Center: {T[n//2, n//2]:.3f}°C")


# Main execution
if __name__ == "__main__":
    # Problem parameters
    L = 1.0  # Plate dimension in meters
    k = 10.0  # Thermal conductivity in W/m-K
    T_left = 100.0  # Temperature of left face in °C
    T_top = 500.0  # Temperature of top face in °C
    T_fluid = 100.0  # Fluid temperature in °C
    h = 10.0  # Convective heat transfer coefficient in W/m²-K

    # Numerical parameters
    n = 50  # Number of grid points in each direction
    max_iter = 10000  # Maximum number of iterations
    tolerance = 1e-6  # Convergence tolerance

    # Solve the problem
    temp_distribution = solve_steady_conduction_case2(
        L, k, T_left, T_top, T_fluid, h, n, max_iter, tolerance
    )

    # Print selected node values for comparison with JP Holman's book
    print_selected_nodes(temp_distribution, n)

    # Plot the results
    plot_results(temp_distribution, L)
