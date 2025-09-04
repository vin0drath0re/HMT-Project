import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
import pandas as pd


def solve_heat_conduction(
    nx,
    ny,
    T_left,
    T_bottom,
    T_right,
    T_top,
    L=1.0,
    W=1.0,
    k=10.0,
    max_iter=10000,
    tolerance=1e-6,
):
    """
    Solve steady-state heat conduction using finite difference method.
    """
    # Grid spacing
    dx = L / (nx - 1)
    dy = W / (ny - 1)

    # Initialize temperature field
    T = np.zeros((ny, nx))

    # Set boundary conditions
    T[:, 0] = T_left  # Left boundary
    T[0, :] = T_bottom  # Bottom boundary
    T[:, -1] = T_right  # Right boundary
    T[-1, :] = T_top  # Top boundary

    # Initialize interior points
    T[1:-1, 1:-1] = (T_left + T_bottom + T_right + T_top) / 4

    # Iterative solution using Gauss-Seidel method
    iter_count = 0
    error = 1.0

    while error > tolerance and iter_count < max_iter:
        T_old = T.copy()

        # Update interior points
        for i in range(1, ny - 1):
            for j in range(1, nx - 1):
                T[i, j] = 0.25 * (T[i + 1, j] + T[i - 1, j] + T[i, j + 1] + T[i, j - 1])

        # Calculate error
        error = np.max(np.abs(T - T_old))
        iter_count += 1

    return T, iter_count, error


def analytical_solution(x, y, L, W, T_left, T_bottom, T_right, T_top, n_terms=100):
    """
    Analytical solution for heat conduction with specified boundary conditions.
    Using separation of variables and Fourier series.
    """
    # Create meshgrid for vectorized calculation
    X, Y = np.meshgrid(x, y)

    # Initialize with the base temperature
    T_analytical = np.ones_like(X) * T_bottom

    # Add contribution from top boundary (different temp)
    delta_T = T_top - T_bottom

    for n in range(
        1, n_terms + 1, 2
    ):  # Only odd terms contribute due to boundary conditions
        coefficient = 4 * delta_T / (n * np.pi)
        T_analytical += (
            coefficient
            * np.sin(n * np.pi * X / L)
            * np.sinh(n * np.pi * Y / L)
            / np.sinh(n * np.pi * W / L)
        )

    return T_analytical


def plot_results(numerical, analytical, x, y, title="Temperature Distribution"):
    """Plot numerical and analytical solutions for comparison."""
    X, Y = np.meshgrid(x, y)

    fig = plt.figure(figsize=(15, 10))

    # Compute absolute error
    error = np.abs(numerical - analytical)

    # Contour plots
    ax4 = fig.add_subplot(234)
    c1 = ax4.contourf(X, Y, numerical, 20, cmap=cm.coolwarm)
    ax4.set_xlabel("X [m]")
    ax4.set_ylabel("Y [m]")
    ax4.set_title("Numerical Solution (Contour)")
    fig.colorbar(c1, ax=ax4)

    ax5 = fig.add_subplot(235)
    c2 = ax5.contourf(X, Y, analytical, 20, cmap=cm.coolwarm)
    ax5.set_xlabel("X [m]")
    ax5.set_ylabel("Y [m]")
    ax5.set_title("Analytical Solution (Contour)")
    fig.colorbar(c2, ax=ax5)

    ax6 = fig.add_subplot(236)
    c3 = ax6.contourf(X, Y, error, 20, cmap=cm.coolwarm)
    ax6.set_xlabel("X [m]")
    ax6.set_ylabel("Y [m]")
    ax6.set_title("Absolute Error (Contour)")
    fig.colorbar(c3, ax=ax6)

    plt.tight_layout()
    return fig


def display_nodal_temperatures_as_table(temp_array, x_coords, y_coords, max_display=10):
    """
    Display nodal temperatures as a pandas DataFrame table.
    If the array is larger than max_display, shows a subset of nodes.

    Args:
        temp_array: 2D numpy array of temperatures
        x_coords: x-coordinates
        y_coords: y-coordinates
        max_display: maximum number of rows/columns to display

    Returns:
        pd.DataFrame: DataFrame containing the temperatures
    """
    ny, nx = temp_array.shape

    # If the grid is too large, sample it
    if nx > max_display or ny > max_display:
        step_x = max(1, nx // max_display)
        step_y = max(1, ny // max_display)

        # Sample the arrays
        temp_subset = temp_array[::step_y, ::step_x]
        y_subset = y_coords[::step_y]
        x_subset = x_coords[::step_x]
    else:
        temp_subset = temp_array
        y_subset = y_coords
        x_subset = x_coords

    # Create DataFrame with x-coordinates as columns and y-coordinates as index
    df = pd.DataFrame(
        temp_subset,
        index=[f"y={y:.3f}" for y in y_subset],
        columns=[f"x={x:.3f}" for x in x_subset],
    )

    # Add row and column labels
    df.index.name = "Y-coordinate"

    return df


# Main code
if __name__ == "__main__":
    # Problem parameters
    L = W = 1.0  # plate dimensions [m]
    k = 10.0  # thermal conductivity [W/m-K]

    # Case 1: Left, bottom, and right at 100°C, top at 500°C
    T_left = T_bottom = T_right = 100.0  # [°C]
    T_top = 500.0  # [°C]

    # Solve with uniform grid
    nx = ny = 101  # number of grid points
    T_numerical, iterations, final_error = solve_heat_conduction(
        nx, ny, T_left, T_bottom, T_right, T_top, L, W, k
    )

    # Generate coordinates for plotting
    x = np.linspace(0, L, nx)
    y = np.linspace(0, W, ny)

    # Calculate analytical solution
    T_analytical = analytical_solution(x, y, L, W, T_left, T_bottom, T_right, T_top)

    # Plot results
    fig = plot_results(T_numerical, T_analytical, x, y)
    plt.savefig("heat_conduction_results_case1.png", dpi=300, bbox_inches="tight")
    plt.show()

    # Display nodal temperatures as a table
    print("\nNumerical Solution - Nodal Temperatures:")
    temp_df = display_nodal_temperatures_as_table(T_numerical, x, y)
    print(temp_df)

    print("\nAnalytical Solution - Nodal Temperatures:")
    analytical_df = display_nodal_temperatures_as_table(T_analytical, x, y)
    print(analytical_df)

    # Calculate error statistics
    error = np.abs(T_numerical - T_analytical)
    print(f"\nConverged after {iterations} iterations with error {final_error}")
    print(f"Maximum difference between numerical and analytical: {np.max(error)}")
    print(f"Average difference between numerical and analytical: {np.mean(error)}")

    # Display error table
    print("\nAbsolute Error Between Solutions:")
    error_df = display_nodal_temperatures_as_table(error, x, y)
    print(error_df)

    # Demonstrate variable mesh capability
    # (In a real implementation, we would use a non-uniform grid with refined mesh near corners)
    print("\nComparing different mesh resolutions:")
    for mesh_size in [21, 41, 81]:
        nx = ny = mesh_size
        T_num, iters, err = solve_heat_conduction(
            nx, ny, T_left, T_bottom, T_right, T_top, L, W, k
        )
        print(
            f"Mesh {mesh_size}x{mesh_size}: {iters} iterations, final error {err:.6f}"
        )
