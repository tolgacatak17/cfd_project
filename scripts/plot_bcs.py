"""Plot staggered-grid locations used by the boundary conditions."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from src.grid import Grid2D


COLORS = {
    "u": "#6E9D84",
    "v": "#6489A3",
    "phi": "#8678A0",
    "target": "#C28B57",
    "ghost": "#A3A3A3",
    "dual": "#B77979",
}


def draw_grid(ax, grid):
    """Draw primary, dual, and ghost-coordinate guides."""
    # Primary and dual grid lines
    for x in grid.x_primary:
        ax.axvline(x, color="0.20", linewidth=0.65, zorder=0)
    for y in grid.y_primary:
        ax.axhline(y, color="0.20", linewidth=0.65, zorder=0)
    for x in grid.x_dual:
        ax.axvline(x, color=COLORS["dual"], linewidth=0.55, alpha=0.38, zorder=0)
    for y in grid.y_dual:
        ax.axhline(y, color=COLORS["dual"], linewidth=0.55, alpha=0.38, zorder=0)

    # Ghost-coordinate guides
    for x in (grid.x_dual_with_ghosts[0], grid.x_dual_with_ghosts[-1]):
        ax.axvline(x, color=COLORS["ghost"], linewidth=0.7, linestyle=":", zorder=0)
    for y in (grid.y_dual_with_ghosts[0], grid.y_dual_with_ghosts[-1]):
        ax.axhline(y, color=COLORS["ghost"], linewidth=0.7, linestyle=":", zorder=0)

    # Domain outline
    ax.add_patch(Rectangle((0.0, 0.0), grid.lx, grid.ly, fill=False,
                           edgecolor="black", linewidth=1.7, zorder=2))


def draw_nodes(ax, x, y, marker, color, label, mask=None, filled=False, size=34):
    """Draw a masked set of staggered-grid nodes."""
    if mask is None:
        mask = np.ones(np.broadcast_shapes(np.shape(x), np.shape(y)), dtype=bool)
    ax.scatter(
        np.asarray(x)[mask], np.asarray(y)[mask], marker=marker, s=size,
        facecolors=color if filled else "white", edgecolors=color,
        linewidths=1.1, label=label, zorder=4,
    )


def format_panel(ax, grid, title):
    """Apply common panel formatting."""
    ax.set_title(title, fontsize=9.5, fontweight="normal", pad=7, linespacing=1.35)
    ax.set_xlim(grid.x_dual_with_ghosts[0] - 0.25 * grid.dx,
                grid.x_dual_with_ghosts[-1] + 0.25 * grid.dx)
    ax.set_ylim(grid.y_dual_with_ghosts[0] - 0.25 * grid.dy,
                grid.y_dual_with_ghosts[-1] + 0.25 * grid.dy)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x", fontsize=9)
    ax.set_ylabel("y", fontsize=9, labelpad=5)
    ax.set_xticks(np.linspace(0.0, grid.lx, grid.nx + 1))
    ax.set_yticks(np.linspace(0.0, grid.ly, grid.ny + 1))
    ax.tick_params(labelsize=7.5, length=2.5)


def plot_ghost_locations(ax, grid):
    """Highlight velocity and pressure ghost points used by the formulas."""
    # Padded coordinates
    phi_x, phi_y = np.meshgrid(grid.x_dual_with_ghosts, grid.y_dual_with_ghosts)
    u_x, u_y = np.meshgrid(grid.x_primary, grid.y_dual_with_ghosts)
    v_x, v_y = np.meshgrid(grid.x_dual_with_ghosts, grid.y_primary)

    # Ghost masks
    phi_ghost = np.ones(grid.phi_padded_shape, dtype=bool)
    phi_ghost[grid.phi_physical] = False
    u_ghost = np.zeros(grid.u_padded_shape, dtype=bool)
    u_ghost[[0, -1], :] = True
    v_ghost = np.zeros(grid.v_padded_shape, dtype=bool)
    v_ghost[:, [0, -1]] = True

    # Ghost-point markers
    draw_nodes(ax, phi_x, phi_y, "o", COLORS["ghost"], r"$\phi$ ghost", phi_ghost, True, 26)
    draw_nodes(ax, u_x, u_y, "s", COLORS["target"], r"$u, u^*$ ghost", u_ghost, True, 30)
    draw_nodes(ax, v_x, v_y, "D", COLORS["v"], r"$v, v^*$ ghost", v_ghost, True, 30)


def plot_wall_locations(ax, grid):
    """Highlight velocity values located directly on the walls."""
    # Physical velocity coordinates
    u_x, u_y = np.meshgrid(grid.x_primary, grid.y_dual)
    v_x, v_y = np.meshgrid(grid.x_dual, grid.y_primary)
    # Wall-node masks
    u_wall = np.zeros(grid.u_shape, dtype=bool)
    u_wall[:, [0, -1]] = True
    v_wall = np.zeros(grid.v_shape, dtype=bool)
    v_wall[[0, -1], :] = True

    # Wall-node markers
    draw_nodes(ax, u_x, u_y, "s", COLORS["u"], r"$u$ wall value", u_wall, True, 33)
    draw_nodes(ax, v_x, v_y, "D", COLORS["v"], r"$v$ wall value", v_wall, True, 33)


def plot_phi_ghost_locations(ax, grid):
    """Highlight the pressure-correction ghost ring and adjacent physical cells."""
    # Padded pressure coordinates
    phi_x, phi_y = np.meshgrid(grid.x_dual_with_ghosts, grid.y_dual_with_ghosts)
    # Physical-cell and ghost-target masks
    physical = np.zeros(grid.phi_padded_shape, dtype=bool)
    physical[grid.phi_physical] = True
    ghost = ~physical
    ghost[0, 0] = False
    ghost[0, -1] = False
    ghost[-1, 0] = False
    ghost[-1, -1] = False

    # Physical and ghost-target markers
    draw_nodes(ax, phi_x, phi_y, "o", COLORS["phi"], r"$\phi^{n+1}$ physical", physical, False, 25)
    draw_nodes(ax, phi_x, phi_y, "o", COLORS["target"], r"$\phi^{n+1}$ ghost target", ghost, True, 30)


def main():
    """Generate the boundary-condition location figure as a PDF."""
    # Grid and figure
    grid = Grid2D(nx=5, ny=5, lx=1.0, ly=1.0)
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.25))

    for ax in axes:
        draw_grid(ax, grid)

    # Boundary-condition locations
    plot_ghost_locations(axes[0], grid)
    plot_wall_locations(axes[1], grid)
    plot_phi_ghost_locations(axes[2], grid)

    format_panel(axes[0], grid, "Velocity ghost locations")
    format_panel(axes[1], grid, "Velocity wall locations")
    format_panel(axes[2], grid, "Pressure-correction ghost locations")

    # Shared legend
    handles, labels = [], []
    for ax in axes:
        panel_handles, panel_labels = ax.get_legend_handles_labels()
        for handle, label in zip(panel_handles, panel_labels):
            if label not in labels:
                handles.append(handle)
                labels.append(label)
    fig.legend(handles, labels, loc="lower center", ncol=len(labels),
               frameon=False, fontsize=8.2, bbox_to_anchor=(0.5, 0.01),
               handletextpad=0.5, columnspacing=1.3)

    # Figure title and layout
    fig.suptitle("Boundary-condition locations on the staggered grid",
                 fontsize=11, fontweight="normal", y=0.99)
    fig.subplots_adjust(left=0.055, right=0.99, bottom=0.20, top=0.84, wspace=0.27)

    # PDF output
    output_dir = Path(__file__).resolve().parents[1] / "plots"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "bcs_locations.pdf"
    fig.savefig(output_path, bbox_inches="tight", facecolor="white")
    print(f"Saved figure to {output_path}")
    if plt.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
