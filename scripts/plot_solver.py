"""Plot staggered velocity fields and time-step diagnostics."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator, NullFormatter, ScalarFormatter

from src.grid import Grid2D
from src.operators import hat_velocities, pressure_from_phi
from tests.test_solver import study_case, adjacent_grid_rms, StudyInstability, SINGLE_N, GRID_SIZES, CFL_VALUES, CFL_FINAL_TIME
from tests.test_solver import TIME_INVERSE_STEPS, TIME_FINAL_TIME, GRID_FINAL_TIME


VELOCITY_CMAP = LinearSegmentedColormap.from_list(
    "muted_blue_neutral_rust",
    ("#456B83", "#AFC2C8", "#F4F1EA", "#D6A393", "#A65E50"),
)
SPEED_CMAP = LinearSegmentedColormap.from_list(
    "muted_speed",
    ("#F4F1EA", "#C7D6D0", "#8EADA9", "#587A96"),
)

# Same gap between titles and panels in every figure
plt.rcParams["figure.constrained_layout.h_pad"] = 0.08


def run_case(grid, dt, Re, steps):
    """Advance a short cavity transient and record solver diagnostics."""
    return study_case(grid, dt, Re, steps)


def plot_fields(grid, u, v, Re, time, output_dir):
    """Plot the discrete face velocities and cell-center speed."""
    # Native staggered values and derived cell-center speed
    u_physical = u[grid.u_physical]
    v_physical = v[grid.v_physical]
    u_hat, v_hat = hat_velocities(u, v, grid)
    speed = np.hypot(u_hat, v_hat)
    x_u_edges = np.arange(grid.nx + 2) * grid.dx - grid.dx / 2
    y_v_edges = np.arange(grid.ny + 2) * grid.dy - grid.dy / 2

    # Round color limits keep the physical velocity scales readable
    u_ticks = MaxNLocator(nbins=5).tick_values(-np.max(np.abs(u_physical)), np.max(np.abs(u_physical)))
    v_ticks = MaxNLocator(nbins=5).tick_values(-np.max(np.abs(v_physical)), np.max(np.abs(v_physical)))
    speed_ticks = MaxNLocator(nbins=5).tick_values(0.0, np.max(speed))
    limits = (np.max(np.abs(u_ticks)), np.max(np.abs(v_ticks)), speed_ticks[-1])
    fields = (
        ("Horizontal velocity $u$", x_u_edges, grid.y_primary, u_physical, VELOCITY_CMAP, -limits[0], limits[0]),
        ("Vertical velocity $v$", grid.x_primary, y_v_edges, v_physical, VELOCITY_CMAP, -limits[1], limits[1]),
        ("Cell-center speed", grid.x_primary, grid.y_primary, speed, SPEED_CMAP, 0.0, limits[2]),
    )

    # Square tiles show stored values without contour interpolation
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.9), layout="compressed")
    for ax, (title, x_edges, y_edges, values, cmap, lower, upper) in zip(axes, fields):
        mesh = ax.pcolormesh(x_edges, y_edges, values, shading="flat", cmap=cmap,
                             vmin=lower, vmax=upper, antialiased=False, rasterized=True)
        ax.set_xlim(0.0, grid.lx)
        ax.set_ylim(0.0, grid.ly)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(title, fontsize=10, fontweight="normal", pad=8)
        ax.set_xlabel("x", fontsize=9)
        ax.set_ylabel("y", fontsize=9, labelpad=5)
        ax.set_xticks(np.linspace(0.0, grid.lx, 5))
        ax.set_yticks(np.linspace(0.0, grid.ly, 5))
        ax.tick_params(labelsize=8, length=3)
        colorbar = fig.colorbar(mesh, ax=ax, fraction=0.05, pad=0.02,
                                ticks=MaxNLocator(nbins=5), format="${x:.2g}$")
        colorbar.ax.tick_params(labelsize=8, length=2)

    fig.suptitle(f"Lid-driven cavity, discrete velocity fields\n"
                 f"$Re={Re:g}$, $N={grid.nx}$, $t={time:g}$",
                 fontsize=11, fontweight="normal", linespacing=1.4)

    output_path = output_dir / "solver_fields.pdf"
    fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    print(f"Saved figure to {output_path}")
    return fig


def plot_pressure(grid, phi, dt, Re, time, output_dir):
    """Plot cell-center pressure, set to zero at the cavity center."""
    pressure = pressure_from_phi(phi, grid, dt, Re)
    j, i = grid.ny // 2, grid.nx // 2
    pressure = pressure - pressure[j - 1:j + 1, i - 1:i + 1].mean()

    # Clip the color range because pressure is singular at the lid corners
    limit = np.percentile(np.abs(pressure), 98)
    fig, ax = plt.subplots(figsize=(5.0, 4.4), layout="compressed")
    mesh = ax.pcolormesh(grid.x_primary, grid.y_primary, pressure, shading="flat",
                         cmap=VELOCITY_CMAP, vmin=-limit, vmax=limit, antialiased=False, rasterized=True)
    colorbar = fig.colorbar(mesh, ax=ax, extend="both", fraction=0.05, pad=0.02,
                            ticks=MaxNLocator(nbins=5), format="${x:.2g}$")
    colorbar.ax.tick_params(labelsize=8, length=2)
    ax.set_aspect("equal")
    ax.set_xlabel("x", fontsize=9)
    ax.set_ylabel("y", fontsize=9, labelpad=5)
    ax.set_xticks(np.linspace(0.0, grid.lx, 5))
    ax.set_yticks(np.linspace(0.0, grid.ly, 5))
    ax.tick_params(labelsize=8, length=3)
    ax.set_title(r"Pressure $\pi$", fontsize=10, fontweight="normal", pad=8)
    fig.suptitle(f"Lid-driven cavity, discrete pressure field\n"
                 f"$Re={Re:g}$, $N={grid.nx}$, $t={time:g}$",
                 fontsize=11, fontweight="normal", linespacing=1.4)

    output_path = output_dir / "solver_pressure.pdf"
    fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    print(f"Saved figure to {output_path}")
    return fig


def plot_diagnostics(times, divergence_max, u_change_max, v_change_max, grid, Re, output_dir):
    """Plot continuity error and velocity change over the transient."""
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4), layout="compressed")

    # Projection accuracy at physical pressure locations
    axes[0].plot(times, divergence_max, color="#587A96", linewidth=1.7)
    axes[0].set_title("Maximum cell-center divergence", fontsize=10, fontweight="normal", pad=8)
    axes[0].set_ylabel(r"$\max |D\mathbf{u}|$", fontsize=9)
    axes[0].set_ylim(bottom=0.0)
    axes[0].yaxis.set_major_locator(MaxNLocator(nbins=5))
    axes[0].ticklabel_format(axis="y", style="sci", scilimits=(-2, 2), useMathText=True)

    # Change between consecutive accepted velocity states
    axes[1].plot(times, u_change_max, color="#587A96", linewidth=1.7, label=r"$u$")
    axes[1].plot(times, v_change_max, color="#B66C5E", linewidth=1.7, linestyle="--", label=r"$v$")
    axes[1].set_title("Velocity change per time step", fontsize=10, fontweight="normal", pad=8)
    axes[1].set_ylabel("Maximum absolute change", fontsize=9)
    axes[1].legend(frameon=False, fontsize=9, ncol=2, loc="best")

    for ax in axes:
        ax.set_xlabel("Time", fontsize=9)
        ax.set_xlim(0.0, times[-1])
        ax.grid(color="0.88", linewidth=0.6)
        ax.tick_params(labelsize=8, length=3)
    axes[1].yaxis.set_major_locator(MaxNLocator(nbins=5))

    fig.suptitle(f"Lid-driven cavity, time-step diagnostics\n"
                 rf"$Re={Re:g}$, $N={grid.nx}$, $\Delta t={times[0]:g}$",
                 fontsize=11, fontweight="normal", linespacing=1.4)

    output_path = output_dir / "solver_diagnostics.pdf"
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.05)
    print(f"Saved figure to {output_path}")
    return fig


def plot_temporal_refinement(Re, output_dir):
    """Plot solution differences across dyadically refined time steps."""
    grid = Grid2D(nx=SINGLE_N, ny=SINGLE_N, lx=1.0, ly=1.0)
    inverse_steps = np.array(TIME_INVERSE_STEPS)
    fields = []

    # Fixed final time isolates the time-step effect on one spatial grid
    for inverse_dt in inverse_steps:
        u, v, phi, _, _, _, _ = run_case(grid, 1.0 / inverse_dt, Re, round(TIME_FINAL_TIME * inverse_dt))
        fields.append((u[grid.u_physical], v[grid.v_physical],
                       pressure_from_phi(phi, grid, 1.0 / inverse_dt, Re)))

    # Each point compares a step size with the next, half-sized step
    u_difference = [np.sqrt(np.mean((fields[k][0] - fields[k + 1][0])**2))
                    for k in range(len(fields) - 1)]
    v_difference = [np.sqrt(np.mean((fields[k][1] - fields[k + 1][1])**2))
                    for k in range(len(fields) - 1)]
    phi_difference = [np.sqrt(np.mean((fields[k][2] - fields[k + 1][2])**2))
                      for k in range(len(fields) - 1)]
    x_values = inverse_steps[:-1]
    refinement = x_values / x_values[0]
    second_order_reference = 0.25 * u_difference[0] * refinement**-2.0
    first_order_reference = 0.5 * phi_difference[0] * refinement**-1.0

    # Logarithmic axes expose the expected second-order slope
    fig, ax = plt.subplots(figsize=(8.0, 4.4), layout="compressed")
    ax.plot(x_values, u_difference, color="#587A96", marker="o", linewidth=1.7,
            markersize=5, label=r"$u$")
    ax.plot(x_values, v_difference, color="#B66C5E", marker="s", linestyle="--",
            linewidth=1.7, markersize=5, label=r"$v$")
    ax.plot(x_values, phi_difference, color="#6E9D84", marker="D", linestyle="-.",
            linewidth=1.7, markersize=5, label=r"$\pi$")
    ax.plot(x_values, second_order_reference, color="0.40", linestyle=":", linewidth=1.4,
            label="Second order reference")
    ax.plot(x_values, first_order_reference, color="0.58", linestyle="--", linewidth=1.2,
            label="First order reference")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(x_values)
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.set_xlabel(r"Inverse time step, $1/\Delta t$", fontsize=9)
    ax.set_ylabel("RMS difference", fontsize=9)
    ax.grid(color="0.88", linewidth=0.6, which="major")
    ax.tick_params(labelsize=8, length=3)
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.02, 1.0))

    fig.suptitle("Temporal refinement of the cavity solver\n"
                 rf"$Re={Re:g}$, $N={grid.nx}$, $t={TIME_FINAL_TIME:g}$",
                 fontsize=11, fontweight="normal", linespacing=1.4)

    output_path = output_dir / "solver_temporal_refinement.pdf"
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.05)
    print(f"Saved figure to {output_path}")
    return fig


def plot_grid_and_cfl(Re, output_dir):
    """Plot RMS differences for fixed-CFL grids and fixed-grid CFL values."""
    final_time = GRID_FINAL_TIME
    grid_sizes = GRID_SIZES[1:]
    grid_fields = []

    # Grid refinement uses dyadic sizes and a constant lid-based CFL number
    for N in grid_sizes:
        grid = Grid2D(nx=N, ny=N, lx=1.0, ly=1.0)
        dt = 0.25 * grid.dx
        steps = round(final_time / dt)
        dt = final_time / steps
        u, v, phi, _, _, _, _ = run_case(grid, dt, Re, steps)
        grid_fields.append((u[grid.u_physical], v[grid.v_physical],
                            pressure_from_phi(phi, grid, dt, Re)))

    # Fine-grid values are averaged onto the coarse grid; the singular lid corners are excluded
    grid_differences = {"u": [], "v": [], "pi": []}
    inverse_dx = []
    for k, N in enumerate(grid_sizes):
        if k == 0:
            # N=8 is compared with a separately computed N=4 solution
            coarse_grid = Grid2D(nx=4, ny=4, lx=1.0, ly=1.0)
            u, v, phi, _, _, _, _ = run_case(coarse_grid, 0.25 / 4, Re, 2)
            coarse_pi = pressure_from_phi(phi, coarse_grid, 0.25 / 4, Re)
            coarse_u, coarse_v = u[coarse_grid.u_physical], v[coarse_grid.v_physical]
        else:
            coarse_u, coarse_v, coarse_pi = grid_fields[k - 1]
        rms = adjacent_grid_rms((coarse_u, coarse_v, coarse_pi), grid_fields[k])
        for name in grid_differences:
            grid_differences[name].append(rms[name])
        inverse_dx.append(N)

    # Reference slopes over the finer grids, where the differences follow a clear order
    fine_dx = np.array(inverse_dx[3:])
    refinement = fine_dx / fine_dx[0]
    second_order_reference = 0.4 * grid_differences["v"][3] * refinement**-2.0
    first_order_reference = 1.6 * grid_differences["u"][3] * refinement**-1.0

    # RMS grid differences against reciprocal coarse spacing
    grid_fig, grid_ax = plt.subplots(figsize=(8.0, 4.4), layout="compressed")
    grid_ax.loglog(inverse_dx, grid_differences["u"], color="#587A96", marker="o",
                   linewidth=1.7, markersize=5, label=r"$u$")
    grid_ax.loglog(inverse_dx, grid_differences["v"], color="#B66C5E", marker="s",
                   linestyle="--", linewidth=1.7, markersize=5, label=r"$v$")
    grid_ax.loglog(inverse_dx, grid_differences["pi"], color="#6E9D84", marker="D",
                   linestyle="-.", linewidth=1.7, markersize=5, label=r"$\pi$")
    grid_ax.loglog(fine_dx, second_order_reference, color="0.40", linestyle=":", linewidth=1.4,
                   label="Second order reference")
    grid_ax.loglog(fine_dx, first_order_reference, color="0.58", linestyle="--", linewidth=1.2,
                   label="First order reference")
    grid_ax.set_xscale("log", base=2)
    grid_ax.set_xticks(inverse_dx)
    grid_ax.xaxis.set_major_formatter(ScalarFormatter())
    grid_ax.xaxis.set_minor_formatter(NullFormatter())
    grid_ax.set_xlabel(r"Fine-grid resolution, $N=1/\Delta x$", fontsize=9)
    grid_ax.set_ylabel("RMS difference", fontsize=9)
    grid_ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    grid_ax.grid(color="0.88", linewidth=0.6, which="major")
    grid_ax.tick_params(labelsize=8, length=3)
    grid_fig.suptitle("Grid refinement: adjacent meshes, face-average restriction\n"
                      rf"$Re={Re:g}$, $\mathrm{{CFL}}=0.25$, $t={final_time:g}$, lid corners excluded",
                      fontsize=11, fontweight="normal", linespacing=1.4)
    grid_path = output_dir / "solver_grid_refinement.pdf"
    grid_fig.savefig(grid_path, bbox_inches="tight", pad_inches=0.05)
    print(f"Saved figure to {grid_path}")

    # CFL sensitivity uses one grid and a common final time
    grid = Grid2D(nx=SINGLE_N, ny=SINGLE_N, lx=1.0, ly=1.0)
    cfl_values = CFL_VALUES
    final_time = CFL_FINAL_TIME
    cfl_fields = []
    for cfl in cfl_values:
        dt = cfl * grid.dx
        steps = round(final_time / dt)
        if not np.isclose(steps * dt, final_time):
            raise ValueError("CFL study final time must be an exact multiple of dt")
        try:
            u, v, _, _, _, _, _ = run_case(grid, dt, Re, steps)
            cfl_fields.append((u[grid.u_physical], v[grid.v_physical]))
        except StudyInstability as error:
            print(f"Detected instability: {error}", flush=True)
            cfl_fields.append(None)

    # Compare each field with the smallest-CFL run on the same grid
    cfl_differences = {"u": [], "v": []}
    for fields in cfl_fields[1:]:
        for component, name in enumerate(("u", "v")):
            difference = np.nan if fields is None else np.sqrt(np.mean((fields[component] - cfl_fields[0][component])**2))
            cfl_differences[name].append(difference)

    # RMS differences show time-step effects where profile curves overlap
    cfl_fig, cfl_ax = plt.subplots(figsize=(8.0, 4.4), layout="compressed")
    cfl_ax.plot(cfl_values[1:], cfl_differences["u"], color="#587A96", marker="o",
                linewidth=1.7, markersize=5, label=r"$u$")
    cfl_ax.plot(cfl_values[1:], cfl_differences["v"], color="#B66C5E", marker="s",
                linestyle="--", linewidth=1.7, markersize=5, label=r"$v$")
    cfl_ax.set_xscale("linear")
    cfl_ax.set_xticks((0, 0.5, 1, 1.5, 2, 2.5))
    cfl_ax.set_xlim(0.0, 2.6)
    cfl_ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3), useMathText=True)
    cfl_ax.set_xlabel(r"Lid CFL, $U_{\mathrm{lid}}\Delta t/\Delta x$", fontsize=9)
    cfl_ax.set_ylabel("RMS difference", fontsize=9)
    for cfl, fields in zip(cfl_values, cfl_fields):
        if fields is None:
            cfl_ax.axvline(cfl, color="0.45", linestyle=":", linewidth=1)
            cfl_ax.text(cfl - 0.03, 0.97, "Unstable", transform=cfl_ax.get_xaxis_transform(),
                        ha="right", va="top", fontsize=8)
    cfl_ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    cfl_ax.grid(color="0.88", linewidth=0.6, which="major")
    cfl_ax.tick_params(labelsize=8, length=3)
    cfl_fig.suptitle("CFL sensitivity on a fixed grid\n"
                     rf"$Re={Re:g}$, $N={grid.nx}$, $t={final_time:g}$; reference $\mathrm{{CFL}}=0.125$",
                     fontsize=11, fontweight="normal", linespacing=1.4)
    cfl_path = output_dir / "solver_cfl_sensitivity.pdf"
    cfl_fig.savefig(cfl_path, bbox_inches="tight", pad_inches=0.05)
    print(f"Saved figure to {cfl_path}")
    return grid_fig, cfl_fig


def main():
    """Generate solver field and diagnostic figures as PDFs."""
    # Longer square-grid transient for solver visualization
    grid = Grid2D(nx=SINGLE_N, ny=SINGLE_N, lx=1.0, ly=1.0)
    dt, Re, steps = 0.01, 100.0, 1000
    u, v, phi, times, divergence_max, u_change_max, v_change_max = run_case(grid, dt, Re, steps)

    # PDF output
    output_dir = Path(__file__).resolve().parents[1] / "plots"
    output_dir.mkdir(exist_ok=True)
    figures = [
        plot_fields(grid, u, v, Re, times[-1], output_dir),
        plot_pressure(grid, phi, dt, Re, times[-1], output_dir),
        plot_diagnostics(times, divergence_max, u_change_max, v_change_max, grid, Re, output_dir),
        plot_temporal_refinement(Re, output_dir),
    ]
    figures.extend(plot_grid_and_cfl(Re, output_dir))
    if plt.get_backend().lower() != "agg":
        plt.show()
    for fig in figures:
        plt.close(fig)


if __name__ == "__main__":
    main()
