import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, AutoMinorLocator


def friction_factor(Re, rel_roughness, initial_guess=0.02, tol=1e-6, max_iter=50):
    """
    Solve the Colebrook equation for friction factor using Newton-Raphson method

    Parameters:
        Re: Reynolds number
        rel_roughness: Relative roughness (ε/D)
        initial_guess: Initial guess for friction factor
        tol: Tolerance for convergence
        max_iter: Maximum number of iterations

    Returns:
        f: Darcy friction factor
    """
    f = initial_guess

    for _ in range(max_iter):
        # Colebrook equation: 1/sqrt(f) = -2.0 * log10((rel_roughness/3.7) + 2.51/(Re*sqrt(f)))
        # Let F(f) = 1/sqrt(f) + 2.0 * log10((rel_roughness/3.7) + 2.51/(Re*sqrt(f)))
        # F'(f) = derivative of F with respect to f

        sqrt_f = np.sqrt(f)
        term = rel_roughness / 3.7 + 2.51 / (Re * sqrt_f)

        F = 1 / sqrt_f + 2.0 * np.log10(term)
        F_prime = (
            -0.5 * f ** (-1.5)
            - (2.0 * np.log10(np.e) * 2.51 / (Re * 2 * f * sqrt_f)) / term
        )

        # Newton-Raphson update
        f_new = f - F / F_prime

        # Check for convergence
        if abs(f_new - f) < tol:
            return f_new

        f = f_new

    return f


# Generate Moody's chart
def create_moodys_chart():
    # Range of Reynolds numbers (log scale)
    Re_range = np.logspace(3, 8, 100)  # 10^3 to 10^8

    # Range of relative roughness values
    rel_roughness_values = [
        0,
        1e-6,
        5e-6,
        1e-5,
        5e-5,
        1e-4,
        2e-4,
        4e-4,
        6e-4,
        8e-4,
        1e-3,
        2e-3,
        4e-3,
        6e-3,
        8e-3,
        1e-2,
        1.5e-2,
        2e-2,
        3e-2,
        4e-2,
        5e-2,
    ]

    plt.figure(figsize=(12, 8))

    # Laminar flow region: f = 64/Re for Re < 2300
    Re_laminar = np.linspace(500, 2300, 50)
    f_laminar = 64 / Re_laminar
    plt.loglog(
        Re_laminar, f_laminar, "k-", linewidth=2, label="Laminar flow (f = 64/Re)"
    )

    # Calculate and plot friction factors for each relative roughness
    for roughness in rel_roughness_values:
        f_values = np.array([friction_factor(Re, roughness) for Re in Re_range])

        if roughness == 0:
            plt.loglog(
                Re_range, f_values, "b-", linewidth=2, label="Smooth pipe (ε/D = 0)"
            )
        else:
            label = (
                f"ε/D = {roughness:.6f}"
                if roughness < 1e-3
                else f"ε/D = {roughness:.4f}"
            )
            plt.loglog(Re_range, f_values, linewidth=1, label=label)

    # Customize the plot
    plt.xlabel("Reynolds Number (Re)", fontsize=14)
    plt.ylabel("Darcy Friction Factor (f)", fontsize=14)
    plt.title("Moody's Chart - Friction Factor for Pipe Flow", fontsize=16)
    plt.grid(True, which="both", linestyle="--", alpha=0.7)
    plt.xlim(500, 10**8)
    plt.ylim(0.008, 0.1)

    # Add legend with smaller font size and outside the plot
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=10)

    plt.tight_layout(rect=[0, 0, 1, 0.95])  # Adjust layout to make room for legend
    plt.savefig("moodys_chart.png", dpi=300, bbox_inches="tight")
    plt.show()


# Execute the code to create Moody's chart
create_moodys_chart()
