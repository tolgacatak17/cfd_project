from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from src.grid import Grid2D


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
    grid = Grid2D(nx=5, ny=5, lx=1.0, ly=1.0)

    # Allocate arrays to define the plotted physical and ghost point locations.
    pressure = np.zeros(grid.pressure_padded_shape)
    u = np.zeros(grid.u_padded_shape)
    v = np.zeros(grid.v_padded_shape)

    # Create coordinate matrices matching each padded field array.
    pressure_X, pressure_Y = np.meshgrid(
        grid.x_dual_with_ghosts, grid.y_dual_with_ghosts
    )
    u_X, u_Y = np.meshgrid(grid.x_primary, grid.y_dual_with_ghosts)
    v_X, v_Y = np.meshgrid(grid.x_dual_with_ghosts, grid.y_primary)

    # Mark physical and ghost entries for pressure.
    pressure_is_physical = np.zeros(pressure.shape, dtype=bool)
    pressure_is_physical[grid.pressure_physical] = True
    pressure_is_ghost = ~pressure_is_physical

    # Mark physical, boundary, and ghost entries for u.
    u_is_physical = np.zeros(u.shape, dtype=bool)
    u_is_physical[grid.u_physical] = True
    u_is_ghost = ~u_is_physical
    u_is_boundary = u_is_physical & (
        np.isclose(u_X, 0.0) | np.isclose(u_X, grid.lx)
    )
    u_is_interior = u_is_physical & ~u_is_boundary

    # Mark physical, boundary, and ghost entries for v.
    v_is_physical = np.zeros(v.shape, dtype=bool)
    v_is_physical[grid.v_physical] = True
    v_is_ghost = ~v_is_physical
    v_is_boundary = v_is_physical & (
        np.isclose(v_Y, 0.0) | np.isclose(v_Y, grid.ly)
    )
    v_is_interior = v_is_physical & ~v_is_boundary

    # Draw the staggered mesh and its points.
    fig, ax = plt.subplots(figsize=(8, 7))

    # Primary mesh lines are black.
    for x in grid.x_primary:
        ax.axvline(x, color="black", linewidth=0.7, zorder=0)
    for y in grid.y_primary:
        ax.axhline(y, color="black", linewidth=0.7, zorder=0)

    # Dual mesh lines are faint red guides.
    for x in grid.x_dual:
        ax.axvline(x, color="tab:red", linewidth=0.6, alpha=0.25, zorder=0)
    for y in grid.y_dual:
        ax.axhline(y, color="tab:red", linewidth=0.6, alpha=0.25, zorder=0)

    # Dotted lines mark the outer ghost-coordinate rows and columns.
    for x in (grid.x_dual_with_ghosts[0], grid.x_dual_with_ghosts[-1]):
        ax.axvline(x, color="0.6", linewidth=0.7, linestyle=":", zorder=0)
    for y in (grid.y_dual_with_ghosts[0], grid.y_dual_with_ghosts[-1]):
        ax.axhline(y, color="0.6", linewidth=0.7, linestyle=":", zorder=0)

    # The physical domain has a thick black outline.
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

    # Pressure correction points are red circles.
    draw_points(
        ax, pressure_X, pressure_Y, pressure_is_physical,
        "o", "tab:red", "pressure interior"
    )
    draw_points(
        ax, pressure_X, pressure_Y, pressure_is_ghost,
        "o", "0.55", "pressure ghost", filled=True
    )

    # Horizontal velocity points are green squares.
    draw_points(ax, u_X, u_Y, u_is_interior,
                "s", "tab:green", "u interior")
    draw_points(ax, u_X, u_Y, u_is_boundary,
                "s", "tab:green", "u boundary", filled=True)
    draw_points(ax, u_X, u_Y, u_is_ghost,
                "s", "0.55", "u ghost", filled=True)

    # Vertical velocity points are blue diamonds.
    draw_points(ax, v_X, v_Y, v_is_interior,
                "D", "tab:blue", "v interior")
    draw_points(ax, v_X, v_Y, v_is_boundary,
                "D", "tab:blue", "v boundary", filled=True)
    draw_points(ax, v_X, v_Y, v_is_ghost,
                "D", "0.55", "v ghost", filled=True)

    # Show the complete padded grid, including its ghost points.
    ax.set_xlim(
        grid.x_dual_with_ghosts[0] - 0.3 * grid.dx,
        grid.x_dual_with_ghosts[-1] + 0.3 * grid.dx,
    )
    ax.set_ylim(
        grid.y_dual_with_ghosts[0] - 0.3 * grid.dy,
        grid.y_dual_with_ghosts[-1] + 0.3 * grid.dy,
    )
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Staggered grid with ghost points")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8)

    # Save the figure in the project's plots folder, then display it.
    fig.tight_layout()
    output_dir = Path(__file__).resolve().parents[1] / "plots"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "staggered_grid.png"
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    print(f"Saved figure to {output_path}")
    plt.show()


if __name__ == "__main__":
    main()
