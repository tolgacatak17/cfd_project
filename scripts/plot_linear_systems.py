"""Plot sparse matrix structures for the staggered-grid systems."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.grid import Grid2D
from src.linear_systems import (
    assemble_predictor_u,
    assemble_predictor_v,
    assemble_pressure_correction,
)


MATRIX_COLORS = {
    "u": "#587A96",
    "v": "#B66C5E",
    "phi": "#6E9D84",
}

# Same gap between titles and panels in every figure
plt.rcParams["figure.constrained_layout.h_pad"] = 0.08


def assemble_plot_matrices(grid):
    """Assemble representative u, v, and pressure-correction matrices."""
    ny, nx = grid.ny, grid.nx
    u = np.zeros(grid.u_padded_shape)
    v = np.zeros(grid.v_padded_shape)
    phi_x_gradient = np.zeros(grid.u_padded_shape)
    phi_y_gradient = np.zeros(grid.v_padded_shape)

    # Zero fields isolate the matrix structure from the right-hand side
    N_u = np.zeros((ny, nx - 1))
    N_v = np.zeros((ny - 1, nx))
    L_u = np.zeros((ny, nx - 1))
    L_v = np.zeros((ny - 1, nx))

    A_u, _ = assemble_predictor_u(
        u, N_u, N_u, L_u, phi_x_gradient, grid, 0.01, 100.0,
        0.0, 0.0, 0.0, 0.0,
    )
    A_v, _ = assemble_predictor_v(
        v, N_v, N_v, L_v, phi_y_gradient, grid, 0.01, 100.0,
        0.0, 0.0, 0.0, 0.0,
    )
    A_phi, _ = assemble_pressure_correction(
        u, v, grid, 0.01, 0.0, 0.0, 0.0, 0.0,
    )
    return (("$u$ predictor", A_u, MATRIX_COLORS["u"]),
            ("$v$ predictor", A_v, MATRIX_COLORS["v"]),
            ("Pressure correction", A_phi, MATRIX_COLORS["phi"]))


def plot_matrix(ax, matrix, label, color):
    """Plot one flattened sparse matrix pattern."""
    ax.spy(matrix, markersize=2.0, color=color)
    size = matrix.shape[0]
    ticks = np.array((0, size // 2, size - 1))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xlim(-1, size)
    ax.set_ylim(size, -1)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(f"{label}\n{size} unknowns", fontsize=10, fontweight="normal", linespacing=1.3)
    ax.set_xlabel("Column (flattened index)", fontsize=9)
    ax.set_ylabel("Row (flattened index)", fontsize=9, labelpad=5)
    ax.xaxis.tick_bottom()
    ax.tick_params(labelsize=8, length=3)


def main():
    """Generate the sparse-system structure figure as a PDF."""
    # Unit-square plotting grid
    grid = Grid2D(nx=16, ny=16, lx=1.0, ly=1.0)
    matrices = assemble_plot_matrices(grid)

    # Three-panel sparsity figure
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.6), layout="compressed")
    for ax, (label, matrix, color) in zip(axes, matrices):
        plot_matrix(ax, matrix, label, color)

    fig.suptitle(f"Sparse matrix structure\n$N={grid.nx}$", fontsize=11, fontweight="normal", linespacing=1.4)

    # PDF output
    output_dir = Path(__file__).resolve().parents[1] / "plots"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "linear_systems_sparsity.pdf"
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.05)
    print(f"Saved figure to {output_path}")
    if plt.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
