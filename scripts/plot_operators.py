"""Operator comparison and convergence plots."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, NullFormatter, NullLocator

from src.grid import Grid2D
from src.operators import (
    convective_u,
    convective_v,
    divergence,
    gradient_x,
    gradient_y,
    laplace_phi,
    laplace_u,
    laplace_v,
)

OPERATOR_COLORS = {
    "divergence": "#587A96",
    "gradient_x": "#5F907F",
    "gradient_y": "#85AA8E",
    "laplace_phi": "#806B9F",
    "laplace_u": "#A08BB8",
    "laplace_v": "#655582",
    "convective_u": "#B66C5E",
    "convective_v": "#CF9475",
}

CONTOUR_CMAP = LinearSegmentedColormap.from_list(
    "muted_blue_neutral_rust",
    ("#456B83", "#AFC2C8", "#F4F1EA", "#D6A393", "#A65E50"),
)

OPERATOR_LINESTYLES = {
    "divergence": "-",
    "gradient_x": "-",
    "gradient_y": "--",
    "laplace_phi": "-",
    "laplace_u": "--",
    "laplace_v": ":",
    "convective_u": "-",
    "convective_v": "--",
}

# Same gap between titles and panels in every figure
plt.rcParams["figure.constrained_layout.h_pad"] = 0.08


def make_fields(grid):
    """Sample smooth manufactured fields on the staggered grid."""
    # Manufactured-field wavenumbers
    ax = np.pi / grid.lx
    by = np.pi / grid.ly
    u = np.zeros(grid.u_padded_shape)
    v = np.zeros(grid.v_padded_shape)
    phi = np.zeros(grid.phi_padded_shape)

    # Padded staggered coordinates in NumPy [j, i] order
    x_u, y_u = np.meshgrid(grid.x_primary, grid.y_dual_with_ghosts)
    x_v, y_v = np.meshgrid(grid.x_dual_with_ghosts, grid.y_primary)
    x_phi, y_phi = np.meshgrid(grid.x_dual_with_ghosts, grid.y_dual_with_ghosts)

    def u_fn(x, y):
        """Evaluate the horizontal-velocity field."""
        return np.sin(ax * x) * np.cos(by * y)

    def v_fn(x, y):
        """Evaluate the vertical-velocity field."""
        return np.cos(ax * x) * np.sin(by * y)

    def phi_fn(x, y):
        """Evaluate the scalar field."""
        return np.sin(ax * x) * np.sin(by * y)

    # Analytic field values at physical and ghost locations
    u[:] = u_fn(x_u, y_u)
    v[:] = v_fn(x_v, y_v)
    phi[:] = phi_fn(x_phi, y_phi)
    return u, v, phi, u_fn, v_fn, phi_fn, ax, by


def operator_results(grid):
    """Return operator labels, coordinates, discrete values, and exact values."""
    u, v, phi, u_fn, v_fn, phi_fn, ax, by = make_fields(grid)

    # Physical operator-output coordinates
    x_phi, y_phi = np.meshgrid(grid.x_dual, grid.y_dual)
    x_gx, y_gx = np.meshgrid(grid.x_primary, grid.y_dual)
    x_gy, y_gy = np.meshgrid(grid.x_dual, grid.y_primary)
    x_lphi, y_lphi = np.meshgrid(grid.x_dual, grid.y_dual)
    x_lu, y_lu = np.meshgrid(grid.x_primary[1:-1], grid.y_dual)
    x_lv, y_lv = np.meshgrid(grid.x_dual, grid.y_primary[1:-1])

    # Analytic derivatives
    exact_divergence = (ax + by) * np.cos(ax * x_phi) * np.cos(by * y_phi)
    exact_gradient_x = ax * np.cos(ax * x_gx) * np.sin(by * y_gx)
    exact_gradient_y = by * np.sin(ax * x_gy) * np.cos(by * y_gy)
    exact_laplace_phi = -(ax**2 + by**2) * phi_fn(x_lphi, y_lphi)
    exact_laplace_u = -(ax**2 + by**2) * u_fn(x_lu, y_lu)
    exact_laplace_v = -(ax**2 + by**2) * v_fn(x_lv, y_lv)

    # Analytic convective terms
    exact_convective_u = -(
        u_fn(x_lu, y_lu) * ax * np.cos(ax * x_lu) * np.cos(by * y_lu)
        - v_fn(x_lu, y_lu) * by * np.sin(ax * x_lu) * np.sin(by * y_lu)
    )
    exact_convective_v = -(
        u_fn(x_lv, y_lv) * -ax * np.sin(ax * x_lv) * np.sin(by * y_lv)
        + v_fn(x_lv, y_lv) * by * np.cos(ax * x_lv) * np.cos(by * y_lv)
    )

    # Operator labels and field formulas
    return [
        ("divergence",
         "Divergence, $\\nabla\\cdot\\mathbf{{u}}$\n"
         "$u=\\sin(\\pi x)\\cos(\\pi y),\\quad "
         "v=\\cos(\\pi x)\\sin(\\pi y)$",
         grid.x_dual, grid.y_dual, divergence(u, v, grid), exact_divergence),
        ("gradient_x",
         "$x$-gradient, $G_x(\\phi)$\n"
         "$\\phi(x,y)=\\sin(\\pi x)\\sin(\\pi y)$",
         grid.x_primary, grid.y_dual,
         gradient_x(phi, grid)[1:-1, :], exact_gradient_x),
        ("gradient_y",
         "$y$-gradient, $G_y(\\phi)$\n"
         "$\\phi(x,y)=\\sin(\\pi x)\\sin(\\pi y)$",
         grid.x_dual, grid.y_primary,
         gradient_y(phi, grid)[:, 1:-1], exact_gradient_y),
        ("laplace_phi",
         "Scalar Laplacian, $L(\\phi)=\\nabla^2\\phi$\n"
         "$\\phi(x,y)=\\sin(\\pi x)\\sin(\\pi y)$",
         grid.x_dual, grid.y_dual,
         laplace_phi(phi, grid), exact_laplace_phi),
        ("laplace_u",
         "$u$-velocity Laplacian, $L(u)=\\nabla^2u$\n"
         "$u(x,y)=\\sin(\\pi x)\\cos(\\pi y)$",
         grid.x_primary[1:-1], grid.y_dual,
         laplace_u(u, grid), exact_laplace_u),
        ("laplace_v",
         "$v$-velocity Laplacian, $L(v)=\\nabla^2v$\n"
         "$v(x,y)=\\cos(\\pi x)\\sin(\\pi y)$",
         grid.x_dual, grid.y_primary[1:-1],
         laplace_v(v, grid), exact_laplace_v),
        ("convective_u",
         "$u$-convection, $N_u=-\\mathbf{{u}}\\cdot\\nabla u$\n"
         "$u=\\sin(\\pi x)\\cos(\\pi y),\\quad "
         "v=\\cos(\\pi x)\\sin(\\pi y)$",
         grid.x_primary[1:-1], grid.y_dual,
         convective_u(u, v, grid), exact_convective_u),
        ("convective_v",
         "$v$-convection, $N_v=-\\mathbf{{u}}\\cdot\\nabla v$\n"
         "$u=\\sin(\\pi x)\\cos(\\pi y),\\quad "
         "v=\\cos(\\pi x)\\sin(\\pi y)$",
         grid.x_dual, grid.y_primary[1:-1],
         convective_v(u, v, grid), exact_convective_v),
    ]


def format_colorbar(value, _position):
    """Format colorbar ticks with compact decimal or scientific notation."""
    if value == 0:
        return "0"
    if abs(value) < 1.0e-2 or abs(value) >= 1.0e3:
        exponent = int(np.floor(np.log10(abs(value))))
        mantissa = value / (10**exponent)
        return rf"${mantissa:.1f}\times10^{{{exponent}}}$"
    return f"${value:.3g}$"


def symmetric_ticks(limit):
    """Return clean symmetric colorbar ticks and a covering scale limit."""
    target_step = limit / 2
    exponent = int(np.floor(np.log10(target_step)))
    choices = np.array([1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]) * 10**exponent
    step = choices[np.argmin(np.abs(choices - target_step))]
    ticks = step * np.arange(-2, 3)
    scale_limit = max(limit, abs(ticks[-1]))
    return ticks, scale_limit


def plot_operator(name, label, resolution_label, x, y, discrete, analytic, output_dir):
    """Save an analytical, discrete, and error comparison figure."""
    difference = discrete - analytic
    value_limit = max(float(np.max(np.abs(discrete))), float(np.max(np.abs(analytic))))
    error_limit = float(np.max(np.abs(difference)))
    value_limit = value_limit if value_limit > 0 else 1.0
    error_limit = error_limit if error_limit > 0 else 1.0e-14

    # Shared analytical and discrete color scale
    value_ticks, value_limit = symmetric_ticks(value_limit)
    error_ticks, error_limit = symmetric_ticks(error_limit)
    x_mesh, y_mesh = np.meshgrid(x, y)

    # Three-panel layout
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.9), layout="compressed")
    meshes = [
        axes[0].pcolormesh(
            x_mesh, y_mesh, analytic, cmap=CONTOUR_CMAP,
            vmin=-value_limit, vmax=value_limit, shading="nearest",
            antialiased=False, rasterized=True,
        ),
        axes[1].pcolormesh(
            x_mesh, y_mesh, discrete, cmap=CONTOUR_CMAP,
            vmin=-value_limit, vmax=value_limit, shading="nearest",
            antialiased=False, rasterized=True,
        ),
        axes[2].pcolormesh(
            x_mesh, y_mesh, difference, cmap=CONTOUR_CMAP,
            vmin=-error_limit, vmax=error_limit, shading="nearest",
            antialiased=False, rasterized=True,
        ),
    ]

    panel_titles = ("Analytical", "Discrete", "Difference")
    for ax, mesh, panel_title, ticks, colorbar_label in zip(
        axes,
        meshes,
        panel_titles,
        (value_ticks, value_ticks, error_ticks),
        ("Value", "Value", "Difference"),
    ):
        ax.set_title(panel_title, fontsize=10, pad=8)
        ax.set_xlabel("x", fontsize=9)
        ax.set_ylabel("y", fontsize=9, labelpad=5)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks(np.linspace(0.0, 1.0, 5))
        ax.set_yticks(np.linspace(0.0, 1.0, 5))
        ax.tick_params(labelsize=8, length=3)

        # Panel formatting and colorbars
        colorbar = fig.colorbar(mesh, ax=ax, ticks=ticks, fraction=0.05, pad=0.02)
        colorbar.set_label(colorbar_label, fontsize=9, labelpad=5)
        colorbar.ax.yaxis.set_major_formatter(FuncFormatter(format_colorbar))
        colorbar.ax.tick_params(labelsize=8, length=2)

    fig.suptitle(f"{label},  {resolution_label}", fontsize=11, fontweight="normal", linespacing=1.4)
    output_path = output_dir / f"operator_{name}.pdf"
    fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    print(f"Saved {output_path}")
    if plt.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


def plot_convergence(output_dir):
    """Plot RMS error against inverse spacing with order references."""
    # Unit-square refinement grids
    resolutions = [16, 32, 64, 128, 256, 512, 1024]
    grids = [Grid2D(nx=n, ny=n, lx=1.0, ly=1.0) for n in resolutions]
    inverse_spacing = np.array([1.0 / grid.dx for grid in grids])

    # RMS errors
    names = [entry[0] for entry in operator_results(grids[0])]
    errors = {name: [] for name in names}
    for grid in grids:
        for name, _label, _x, _y, discrete, analytic in operator_results(grid):
            errors[name].append(float(np.sqrt(np.mean((discrete - analytic) ** 2))))

    fig, ax = plt.subplots(figsize=(8.0, 4.4), layout="compressed")
    operator_labels = {
        "divergence": "Divergence",
        "gradient_x": "Gradient $x$",
        "gradient_y": "Gradient $y$",
        "laplace_phi": r"Laplacian $\phi$",
        "laplace_u": "Laplacian $u$",
        "laplace_v": "Laplacian $v$",
        "convective_u": "Convection $u$",
        "convective_v": "Convection $v$",
    }
    markers = ("o", "s", "^", "D", "v", "P", "X", "<")
    for marker, (name, values) in zip(markers, errors.items()):
        values = np.asarray(values)
        # Fitted convergence order
        order = -np.polyfit(np.log(inverse_spacing), np.log(values), 1)[0]
        ax.loglog(
            inverse_spacing,
            values,
            marker=marker,
            color=OPERATOR_COLORS[name],
            linestyle=OPERATOR_LINESTYLES[name],
            linewidth=1.7,
            markersize=5,
            label=f"{operator_labels[name]} ($p={order:.2f}$)",
        )

    # First- and second-order references
    guide_x = inverse_spacing
    ratio = guide_x / inverse_spacing[-1]
    smallest_final_error = min(values[-1] for values in errors.values())
    first_order_anchor = smallest_final_error / 10
    second_order_anchor = smallest_final_error / 2.5
    ax.loglog(guide_x, first_order_anchor * ratio**-1,
              color="0.58", linestyle="--",
              linewidth=1.2, label="First order reference")
    ax.loglog(guide_x, second_order_anchor * ratio**-2,
              color="0.40", linestyle=":",
              linewidth=1.4, label="Second order reference")
    ax.set_ylim(bottom=first_order_anchor / 3)

    ax.set_xlabel(r"Inverse grid spacing, $1/\Delta x$", fontsize=9)
    ax.set_ylabel("RMS error", fontsize=9)
    fig.suptitle("Spatial-operator convergence\n"
                 "Unit-square grids, $N=16$ to $1024$",
                 fontsize=11, fontweight="normal", linespacing=1.4)
    ax.tick_params(labelsize=8, length=3)
    ax.set_xticks(inverse_spacing)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _position: f"{value:.0f}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(color="0.88", linewidth=0.6, which="major")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0),
              fontsize=9, frameon=False)

    output_path = output_dir / "operator_convergence.pdf"
    fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    print(f"Saved {output_path}")
    if plt.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


def main():
    """Generate the operator and convergence figures."""
    # Unit-square plotting grid
    grid = Grid2D(nx=128, ny=128, lx=1.0, ly=1.0)
    print(f"Plot grid: nx={grid.nx}, ny={grid.ny}, dx={grid.dx}, dy={grid.dy}")

    output_dir = Path(__file__).resolve().parents[1] / "plots"
    output_dir.mkdir(exist_ok=True)

    # Individual operator figures
    grid_label = f"$N={grid.nx}$"
    for name, label, x, y, discrete, analytic in operator_results(grid):
        plot_operator(name, label, grid_label, x, y, discrete, analytic, output_dir)

    plot_convergence(output_dir)


if __name__ == "__main__":
    main()
