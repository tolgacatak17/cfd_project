"""Plot the staggered grid and its ghost locations."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from src.grid import Grid2D

# Same gap between titles and panels in every figure
plt.rcParams["figure.constrained_layout.h_pad"] = 0.08


def draw_points(ax, x, y, mask, marker, color, label, filled=False):
    """Draw one group of staggered-grid points."""
    ax.scatter(
        x[mask],
        y[mask],
        marker=marker,
        s=48,
        facecolors=color if filled else "white",
        edgecolors=color,
        linewidths=1.3,
        label=label,
        zorder=3,
    )


def main():
    """Generate the staggered-grid figure."""
    grid = Grid2D(nx=5, ny=5, lx=1.0, ly=1.0)

    # Padded fields
    phi = np.zeros(grid.phi_padded_shape)
    u = np.zeros(grid.u_padded_shape)
    v = np.zeros(grid.v_padded_shape)

    # Padded coordinate arrays
    phi_x, phi_y = np.meshgrid(
        grid.x_dual_with_ghosts, grid.y_dual_with_ghosts
    )
    u_x, u_y = np.meshgrid(grid.x_primary, grid.y_dual_with_ghosts)
    v_x, v_y = np.meshgrid(grid.x_dual_with_ghosts, grid.y_primary)

    # Scalar masks
    phi_is_physical = np.zeros(phi.shape, dtype=bool)
    phi_is_physical[grid.phi_physical] = True
    phi_is_ghost = ~phi_is_physical

    # Horizontal-velocity masks
    u_is_physical = np.zeros(u.shape, dtype=bool)
    u_is_physical[grid.u_physical] = True
    u_is_ghost = ~u_is_physical
    u_is_boundary = u_is_physical & (
        np.isclose(u_x, 0.0) | np.isclose(u_x, grid.lx)
    )
    u_is_interior = u_is_physical & ~u_is_boundary

    # Vertical-velocity masks
    v_is_physical = np.zeros(v.shape, dtype=bool)
    v_is_physical[grid.v_physical] = True
    v_is_ghost = ~v_is_physical
    v_is_boundary = v_is_physical & (
        np.isclose(v_y, 0.0) | np.isclose(v_y, grid.ly)
    )
    v_is_interior = v_is_physical & ~v_is_boundary

    fig, ax = plt.subplots(figsize=(8, 7), layout="compressed")

    # Primary and dual grid lines
    for x in grid.x_primary:
        ax.axvline(x, color="black", linewidth=0.7, zorder=0)
    for y in grid.y_primary:
        ax.axhline(y, color="black", linewidth=0.7, zorder=0)
    for x in grid.x_dual:
        ax.axvline(x, color="#B77979", linewidth=0.6, alpha=0.38, zorder=0)
    for y in grid.y_dual:
        ax.axhline(y, color="#B77979", linewidth=0.6, alpha=0.38, zorder=0)

    # Ghost-coordinate guides
    for x in (grid.x_dual_with_ghosts[0], grid.x_dual_with_ghosts[-1]):
        ax.axvline(x, color="#A3A3A3", linewidth=0.7, linestyle=":", zorder=0)
    for y in (grid.y_dual_with_ghosts[0], grid.y_dual_with_ghosts[-1]):
        ax.axhline(y, color="#A3A3A3", linewidth=0.7, linestyle=":", zorder=0)

    # Domain outline
    ax.add_patch(
        Rectangle(
            (0.0, 0.0),
            grid.lx,
            grid.ly,
            fill=False,
            edgecolor="black",
            linewidth=2.0,
            zorder=2,
        )
    )

    # Scalar markers
    draw_points(ax, phi_x, phi_y, phi_is_physical,
                "o", "#6E9D84", r"$\phi$ interior")
    draw_points(ax, phi_x, phi_y, phi_is_ghost,
                "o", "#A3A3A3", r"$\phi$ ghost", filled=True)

    # Horizontal-velocity markers
    draw_points(ax, u_x, u_y, u_is_interior,
                "s", "#587A96", r"$u$ interior")
    draw_points(ax, u_x, u_y, u_is_boundary,
                "s", "#587A96", r"$u$ boundary", filled=True)
    draw_points(ax, u_x, u_y, u_is_ghost,
                "s", "#A3A3A3", r"$u$ ghost", filled=True)

    # Vertical-velocity markers
    draw_points(ax, v_x, v_y, v_is_interior,
                "D", "#B66C5E", r"$v$ interior")
    draw_points(ax, v_x, v_y, v_is_boundary,
                "D", "#B66C5E", r"$v$ boundary", filled=True)
    draw_points(ax, v_x, v_y, v_is_ghost,
                "D", "#A3A3A3", r"$v$ ghost", filled=True)

    # Plot limits and labels
    ax.set_xlim(
        grid.x_dual_with_ghosts[0] - 0.3 * grid.dx,
        grid.x_dual_with_ghosts[-1] + 0.3 * grid.dx,
    )
    ax.set_ylim(
        grid.y_dual_with_ghosts[0] - 0.3 * grid.dy,
        grid.y_dual_with_ghosts[-1] + 0.3 * grid.dy,
    )
    ax.set_aspect("equal")
    ax.set_xlabel("x", fontsize=9)
    ax.set_ylabel("y", fontsize=9, labelpad=5)
    ax.tick_params(labelsize=8, length=3)
    ax.set_title("Staggered grid with ghost points", fontsize=11, pad=8)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=9, frameon=False)

    # Figure output
    output_dir = Path(__file__).resolve().parents[1] / "plots"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "staggered_grid.pdf"
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.05)
    print(f"Saved figure to {output_path}")
    if plt.get_backend().lower() != "agg":
        plt.show()


if __name__ == "__main__":
    main()
