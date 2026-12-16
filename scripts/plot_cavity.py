"""Create report-ready PDF figures from saved cavity runs."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

from src.run_cavity import BENCHMARK_N, GRID_SIZES, REYNOLDS_NUMBERS


PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_DIR / "results"
PLOTS_DIR = PROJECT_DIR / "plots"
GRID_COLORS = ("#C28B57", "#806B9F", "#6E9D84", "#587A96", "#B66C5E", "#786B5F")
RE_COLORS = {100.0: "#587A96", 400.0: "#6E9D84", 1000.0: "#B66C5E"}
# Smallest u, largest v, and smallest v on the centerlines, Botella and Peyret (1998), Tables 2 and 11
BOTELLA_EXTREMA = {100.0: (-0.2140424, 0.1795728, -0.2538030), 1000.0: (-0.3885698, 0.3769447, -0.5270771)}

# Primary vortex as (stream function, vorticity magnitude, x, y): Ghia Table V; Botella Table 6, mirrored in x
PRIMARY_VORTEX = {
    100.0: {"Ghia et al.": (-0.103423, 3.16646, 0.6172, 0.7344)},
    400.0: {"Ghia et al.": (-0.113909, 2.29469, 0.5547, 0.6055)},
    1000.0: {"Ghia et al.": (-0.117929, 2.04968, 0.5313, 0.5625),
             "Botella": (-0.1189366, 2.067753, 0.5308, 0.5652)},
}

# Contour levels from the papers: Ghia Table III for stream function and vorticity, Botella Table 8 for pressure
STREAM_LEVELS = (-0.1175, -0.115, -0.11, -0.1, -0.09, -0.07, -0.05, -0.03, -0.01, -1.0e-4, -1.0e-5,
                 1.0e-6, 1.0e-5, 5.0e-5, 1.0e-4, 2.5e-4, 5.0e-4, 1.0e-3, 1.5e-3, 3.0e-3)
VORTICITY_LEVELS = (-5.0, -4.0, -3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0)
PRESSURE_LEVELS = (-0.002, 0.0, 0.02, 0.05, 0.07, 0.09, 0.11, 0.12, 0.17, 0.3)
VELOCITY_CMAP = LinearSegmentedColormap.from_list(
    "muted_velocity", ("#456B83", "#AFC2C8", "#F4F1EA", "#D6A393", "#A65E50")
)
SPEED_CMAP = LinearSegmentedColormap.from_list(
    "muted_speed", ("#F4F1EA", "#C7D6D0", "#8EADA9", "#587A96")
)

# Same gap between titles and panels in every figure
plt.rcParams["figure.constrained_layout.h_pad"] = 0.08


def load_cases():
    """Load the cases listed in src.run_cavity and group them by Reynolds number."""
    cases = {}
    for path in (RESULTS_DIR / f"cavity_Re{Re:g}_N{N}.npz" for Re in REYNOLDS_NUMBERS for N in sorted(GRID_SIZES)):
        if not path.exists():
            print(f"Missing {path.name}; run src.run_cavity to include it")
            continue
        with np.load(path) as data:
            case = {name: data[name].copy() for name in data.files}
        required = {"u", "v", "pressure", "x_primary", "y_primary", "x_dual", "y_dual",
                    "Re", "N", "CFL", "time", "converged", "time_history",
                    "change_rate_history", "divergence_history", "residual_u_history",
                    "residual_v_history", "residual_continuity_history"}
        missing = required.difference(case)
        if missing:
            print(f"Skipped outdated result {path.name}; rerun it with src.run_cavity to include it")
            continue
        Re = float(case["Re"])
        cases.setdefault(Re, []).append(case)

    for Re in cases:
        cases[Re].sort(key=lambda case: int(case["N"]))
    return cases


def case_metadata(case):
    """Format the numerical settings recorded with a saved case."""
    state = "steady state" if bool(case["converged"]) else f"not steady at $t={float(case['time']):g}$"
    return rf"$Re={float(case['Re']):g}$, $N={int(case['N'])}$, {state}"


def plot_velocity_fields(case):
    """Plot discrete staggered velocities and cell-center speed."""
    N = int(case["N"])
    dx = float(case["x_primary"][1] - case["x_primary"][0])
    dy = float(case["y_primary"][1] - case["y_primary"][0])
    x_primary, y_primary = case["x_primary"], case["y_primary"]
    u, v = case["u"], case["v"]

    # Cell-center speed uses the arithmetic face averages of the staggered fields
    u_center = (u[:, :-1] + u[:, 1:]) / 2
    v_center = (v[:-1, :] + v[1:, :]) / 2
    speed = np.hypot(u_center, v_center)
    u_limit, v_limit = float(np.max(np.abs(u))), float(np.max(np.abs(v)))
    speed_limit = float(np.max(speed))

    # Tile edges surround each stored value; the axes clip the half tiles at the walls
    x_u_edges = np.arange(N + 2) * dx - dx / 2
    y_v_edges = np.arange(N + 2) * dy - dy / 2
    fields = (
        (r"Horizontal velocity $u$", x_u_edges, y_primary, u,
         VELOCITY_CMAP, -u_limit, u_limit),
        (r"Vertical velocity $v$", x_primary, y_v_edges, v,
         VELOCITY_CMAP, -v_limit, v_limit),
        ("Cell-center speed", x_primary, y_primary, speed,
         SPEED_CMAP, 0.0, speed_limit),
    )

    # Flat-shaded tiles display the discrete values without contour interpolation
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.9), layout="compressed")
    for ax, (title, x_edges, y_edges, values, cmap, lower, upper) in zip(axes, fields):
        mesh = ax.pcolormesh(x_edges, y_edges, values, shading="flat", cmap=cmap,
                             vmin=lower, vmax=upper, antialiased=False, rasterized=True)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(title, fontsize=10, fontweight="normal", pad=8)
        ax.set_xlabel("x", fontsize=9)
        ax.set_ylabel("y", fontsize=9, labelpad=5)
        ax.set_xticks(np.linspace(0.0, 1.0, 5))
        ax.set_yticks(np.linspace(0.0, 1.0, 5))
        ax.tick_params(labelsize=8, length=3)
        colorbar = fig.colorbar(mesh, ax=ax, fraction=0.05, pad=0.02,
                                ticks=MaxNLocator(nbins=5), format="${x:.2g}$")
        colorbar.ax.tick_params(labelsize=8, length=2)

    fig.suptitle(f"Lid-driven cavity, velocity fields\n{case_metadata(case)}",
                 fontsize=11, fontweight="normal", linespacing=1.4)
    output_path = PLOTS_DIR / f"cavity_velocity_Re{float(case['Re']):g}.pdf"
    fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    print(f"Saved figure to {output_path}")
    plt.close(fig)


def centered_pressure(case):
    """Return cell-center pressure, set to zero at the cavity center."""
    N, pressure = int(case["N"]), case["pressure"]
    return pressure - pressure[N // 2 - 1:N // 2 + 1, N // 2 - 1:N // 2 + 1].mean()


def stream_function_and_vorticity(case):
    """Return stream function and vorticity at the cell corners."""
    h = float(case["x_primary"][1] - case["x_primary"][0])
    u, v = case["u"], case["v"]

    # u = d(psi)/dy, integrated upward from psi = 0 on the bottom wall
    stream = np.vstack((np.zeros(u.shape[1]), np.cumsum(u, axis=0) * h))

    # vorticity = dv/dx - du/dy, with ghost values from the wall velocities
    u_padded = np.vstack((-u[0], u, 2.0 - u[-1]))
    v_padded = np.column_stack((-v[:, 0], v, -v[:, -1]))
    return stream, (np.diff(v_padded, axis=1) - np.diff(u_padded, axis=0)) / h


def plot_contours(case):
    """Plot streamlines, vorticity, and pressure at the contour levels of the published figures."""
    stream, vorticity = stream_function_and_vorticity(case)
    corners, centers = (case["x_primary"], case["y_primary"]), (case["x_dual"], case["y_dual"])
    fields = (("Streamlines", *corners, stream, STREAM_LEVELS),
              (r"Vorticity $\omega$", *corners, vorticity, VORTICITY_LEVELS),
              (r"Pressure $\pi$", *centers, centered_pressure(case), PRESSURE_LEVELS))

    # Blue is negative, rust is positive, and gray is zero
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.4), layout="compressed")
    for ax, (title, x, y, values, levels) in zip(axes, fields):
        colors = ["#587A96" if level < 0.0 else "#B66C5E" if level > 0.0 else "0.45" for level in levels]
        contours = ax.contour(x, y, values, levels=levels, colors=colors, linewidths=0.9, linestyles="solid")
        if title != "Streamlines":
            labeled = [level for level in levels if level not in (-0.002, 0.11, 0.12, 0.17)]
            ax.clabel(contours, levels=labeled, fontsize=7, fmt="%g", inline_spacing=2)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(title, fontsize=10, fontweight="normal", pad=8)
        ax.set_xlabel("x", fontsize=9)
        ax.set_ylabel("y", fontsize=9, labelpad=5)
        ax.set_xticks(np.linspace(0.0, 1.0, 5))
        ax.set_yticks(np.linspace(0.0, 1.0, 5))
        ax.tick_params(labelsize=8, length=3)

    fig.suptitle(f"Lid-driven cavity, flow contours\n{case_metadata(case)}",
                 fontsize=11, fontweight="normal", linespacing=1.4)
    output_path = PLOTS_DIR / f"cavity_contours_Re{float(case['Re']):g}.pdf"
    fig.savefig(output_path, bbox_inches="tight", pad_inches=0.05)
    print(f"Saved figure to {output_path}")
    plt.close(fig)


def plot_pressure(case):
    """Plot cell-center pressure, set to zero at the cavity center."""
    pressure = centered_pressure(case)

    # Clip the color range because pressure is singular at the lid corners
    limit = max(float(np.percentile(np.abs(pressure), 98)), 1.0e-12)
    fig, ax = plt.subplots(figsize=(5.0, 4.4), layout="compressed")
    mesh = ax.pcolormesh(case["x_primary"], case["y_primary"], pressure,
                         shading="flat", cmap=VELOCITY_CMAP, vmin=-limit, vmax=limit,
                         antialiased=False, rasterized=True)
    colorbar = fig.colorbar(mesh, ax=ax, extend="both", fraction=0.05, pad=0.02,
                            ticks=MaxNLocator(nbins=5), format="${x:.2g}$")
    colorbar.ax.tick_params(labelsize=8, length=2)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x", fontsize=9)
    ax.set_ylabel("y", fontsize=9, labelpad=5)
    ax.set_xticks(np.linspace(0.0, 1.0, 5))
    ax.set_yticks(np.linspace(0.0, 1.0, 5))
    ax.tick_params(labelsize=8, length=3)

    ax.set_title(r"Pressure $\pi$", fontsize=10, fontweight="normal", pad=8)
    fig.suptitle(f"Lid-driven cavity, pressure field\n{case_metadata(case)}",
                 fontsize=11, fontweight="normal", linespacing=1.4)
    output_path = PLOTS_DIR / f"cavity_pressure_Re{float(case['Re']):g}.pdf"
    fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    print(f"Saved figure to {output_path}")
    plt.close(fig)


def load_benchmark(author, Re, component):
    """Load published centerline values as coordinates and velocities, without omitted entries."""
    columns = {"ghia": {100.0: 1, 400.0: 2, 1000.0: 3}, "botella": {1000.0: 1}}[author]
    if Re not in columns:
        return None
    lines = (PROJECT_DIR / "doc" / f"{author}_{component}_centerline.csv").read_text().splitlines()
    data = np.array([line.split(",") for line in lines if line[0].isdigit()], dtype=float)[:, (0, columns[Re])]
    return data[~np.isnan(data[:, 1])].T


def centerline(case, component):
    """Return one centerline profile, including the prescribed wall values."""
    N = int(case["N"])
    if component == "u":
        return np.r_[0.0, case["y_dual"], 1.0], np.r_[0.0, case["u"][:, N // 2], 1.0]
    return np.r_[0.0, case["x_dual"], 1.0], np.r_[0.0, case["v"][N // 2, :], 0.0]


def print_comparison(Re, cases):
    """Print centerline extrema and RMS differences from the published values."""
    print(f"\nRe={Re:g}{'':16s}min u      max v      min v  RMS from Ghia (u, v)"
          + ("  RMS from Botella (u, v)" if load_benchmark("botella", Re, "u") is not None else ""))
    ghia_u, ghia_v = (load_benchmark("ghia", Re, component)[1] for component in ("u", "v"))
    print(f"{'Ghia et al.':14s}{ghia_u.min():12.5f}{ghia_v.max():11.5f}{ghia_v.min():11.5f}")
    if Re in BOTELLA_EXTREMA:
        print(f"{'Botella':14s}" + "{:12.5f}{:11.5f}{:11.5f}".format(*BOTELLA_EXTREMA[Re]))

    for case in cases:
        u, v = centerline(case, "u"), centerline(case, "v")
        line = f"{'N=' + str(int(case['N'])):14s}{u[1].min():12.5f}{v[1].max():11.5f}{v[1].min():11.5f}"

        # Cubic interpolation moves the computed profile onto the published coordinates
        for author in ("ghia", "botella"):
            if load_benchmark(author, Re, "u") is not None:
                for component, profile in (("u", u), ("v", v)):
                    points, values = load_benchmark(author, Re, component)
                    line += f"{np.sqrt(np.mean((CubicSpline(*profile)(points) - values)**2)):11.2e}"
        print(line)

    # The primary vortex center is the grid point with the smallest stream function
    print(f"{'Primary vortex':14s}{'psi':>12s}{'|vorticity|':>13s}{'x':>9s}{'y':>9s}")
    rows = list(PRIMARY_VORTEX[Re].items())
    for case in cases:
        stream, vorticity = stream_function_and_vorticity(case)
        j, i = np.unravel_index(np.argmin(stream), stream.shape)
        rows.append((f"N={int(case['N'])}", (stream[j, i], abs(vorticity[j, i]),
                                             case["x_primary"][i], case["y_primary"][j])))
    for name, values in rows:
        print(f"{name:14s}" + "{:12.6f}{:13.5f}{:9.4f}{:9.4f}".format(*values))

    # Corner vortex strengths are the largest stream function in the bottom-left and bottom-right quarters
    print(f"{'Corner vortices':16s}{'left psi':>10s}{'right psi':>12s}")
    for case in cases:
        stream, half = stream_function_and_vorticity(case)[0], int(case["N"]) // 2
        print(f"{'N=' + str(int(case['N'])):14s}{stream[:half, :half].max():12.2e}{stream[:half, half + 1:].max():12.2e}")

    # Observed order from RMS differences between successive grids at common points
    points = np.linspace(0.05, 0.95, 181)
    for component in ("u", "v"):
        profiles = [CubicSpline(*centerline(case, component))(points) for case in cases]
        differences = [np.sqrt(np.mean((coarse - fine)**2)) for coarse, fine in zip(profiles[:-1], profiles[1:])]
        orders = [np.log2(first / second) for first, second in zip(differences[:-1], differences[1:])]
        print(f"{component} centerline orders: " + ", ".join(f"{order:.2f}" for order in orders))
    print()


def plot_centerlines(Re, cases):
    """Compare centerline profiles across grids with published values."""
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4), layout="compressed")

    # Extract values directly at the geometric centerlines on the staggered grid
    for index, case in enumerate(cases):
        N = int(case["N"])
        label = f"$N={N}$" + (" (Ghia grid)" if N == BENCHMARK_N else "")
        label += "" if bool(case["converged"]) else ", not steady"
        color = GRID_COLORS[index % len(GRID_COLORS)]
        y, u = centerline(case, "u")
        x, v = centerline(case, "v")
        axes[0].plot(u, y, color=color, linewidth=1.7, label=label)
        axes[1].plot(x, v, color=color, linewidth=1.7, label=label)

    # Published values are independent computations, shown at their tabulated points
    for author, label, marker in (("ghia", "Ghia et al. (1982)", "s"),
                                  ("botella", "Botella and Peyret (1998)", "x")):
        if load_benchmark(author, Re, "u") is None:
            continue
        y, u = load_benchmark(author, Re, "u")
        x, v = load_benchmark(author, Re, "v")
        style = dict(linestyle="none", marker=marker, markersize=5, markerfacecolor="none",
                     color="0.20", markeredgewidth=0.9, label=label, zorder=4)
        axes[0].plot(u, y, **style)
        axes[1].plot(x, v, **style)

    axes[0].set_xlabel("$u$", fontsize=9)
    axes[0].set_ylabel("y", fontsize=9, labelpad=5)
    axes[0].set_title("$u$ along $x=0.5$", fontsize=10, fontweight="normal", pad=8)
    axes[1].set_xlabel("x", fontsize=9)
    axes[1].set_ylabel("$v$", fontsize=9, labelpad=5)
    axes[1].set_title("$v$ along $y=0.5$", fontsize=10, fontweight="normal", pad=8)

    axes[0].set_xlim(-0.5, 1.0)
    axes[0].set_ylim(0.0, 1.0)
    axes[0].set_xticks(np.linspace(-0.5, 1.0, 7))
    axes[0].set_yticks(np.linspace(0.0, 1.0, 5))
    axes[1].set_xlim(0.0, 1.0)
    axes[1].set_ylim(-0.6, 0.6)
    axes[1].set_xticks(np.linspace(0.0, 1.0, 5))
    axes[1].set_yticks(np.linspace(-0.6, 0.6, 7))
    for ax in axes:
        ax.grid(color="0.88", linewidth=0.6)
        ax.tick_params(labelsize=8, length=3)
    axes[1].legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.02, 1.0))

    fig.suptitle(f"Lid-driven cavity, centerline profiles\n$Re={Re:g}$",
                 fontsize=11, fontweight="normal", linespacing=1.4)
    output_path = PLOTS_DIR / f"cavity_centerlines_Re{Re:g}.pdf"
    fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    print(f"Saved figure to {output_path}")
    plt.close(fig)


def plot_steady_history(cases):
    """Plot stopping histories for the finest saved grid at each Reynolds number."""
    history_cases = [group[-1] for group in cases.values()]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.4), layout="compressed")
    for case in history_cases:
        Re = float(case["Re"])
        steps = np.arange(1, len(case["time_history"]) + 1)
        color = RE_COLORS.get(Re, "#806B9F")
        axes[0].semilogy(steps[1:], case["change_rate_history"][1:],
                         color=color, linewidth=1.7,
                         label=rf"$Re={Re:g}$, $N={int(case['N'])}$")
        axes[1].semilogy(steps, case["divergence_history"],
                         color=color, linewidth=0.8,
                         label=rf"$Re={Re:g}$, $N={int(case['N'])}$")

    axes[1].set_ylim(1.0e-17, 1.0e-9)
    tolerance = float(history_cases[0]["steady_tolerance"])
    axes[0].axhline(tolerance, color="0.35", linestyle="--", linewidth=1.0,
                    label="Steady-state limit")
    axes[0].set_title("Rate of velocity change", fontsize=10, fontweight="normal", pad=8)
    axes[0].set_ylabel(r"Maximum $|\partial u/\partial t|$, $|\partial v/\partial t|$", fontsize=9)
    axes[1].set_title("Maximum cell-center divergence", fontsize=10, fontweight="normal", pad=8)
    axes[1].set_ylabel(r"Maximum $|\nabla\cdot\mathbf{u}|$", fontsize=9)

    for ax in axes:
        ax.set_xlabel("Time step", fontsize=9)
        ax.set_xlim(left=0.0)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(color="0.88", linewidth=0.6, which="major")
        ax.tick_params(labelsize=8, length=3)
        ax.legend(frameon=False, fontsize=9, loc="best")

    fig.suptitle("Lid-driven cavity, approach to steady state\n"
                 rf"$\mathrm{{CFL}}={float(history_cases[0]['CFL']):g}$, finest grid for each $Re$",
                 fontsize=11, fontweight="normal", linespacing=1.4)
    output_path = PLOTS_DIR / "cavity_steady_history.pdf"
    fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    print(f"Saved figure to {output_path}")
    plt.close(fig)


def plot_residuals(cases):
    """Plot RMS residuals of the steady momentum and continuity equations."""
    residual_cases = [group[-1] for group in cases.values()]
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.4), layout="compressed")
    residual_names = ("residual_u_history", "residual_v_history", "residual_continuity_history")

    # Continuity holds to rounding error at every step, so absolute residuals are shown
    for case in residual_cases:
        Re = float(case["Re"])
        steps = np.arange(1, len(case["time_history"]) + 1)
        for ax, key in zip(axes, residual_names):
            ax.semilogy(steps, case[key], color=RE_COLORS.get(Re, "#806B9F"),
                        linewidth=0.8 if "continuity" in key else 1.7, label=rf"$Re={Re:g}$, $N={int(case['N'])}$")

    axes[2].set_ylim(1.0e-17, 1.0e-9)
    axes[0].set_title("$x$-momentum", fontsize=10, fontweight="normal", pad=8)
    axes[1].set_title("$y$-momentum", fontsize=10, fontweight="normal", pad=8)
    axes[2].set_title("Continuity", fontsize=10, fontweight="normal", pad=8)
    for ax in axes:
        ax.set_xlabel("Time step", fontsize=9)
        ax.set_xlim(left=0.0)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_ylabel("RMS residual", fontsize=9)
        ax.grid(color="0.88", linewidth=0.6, which="major")
        ax.tick_params(labelsize=8, length=3)
        ax.legend(frameon=False, fontsize=9, loc="best")

    fig.suptitle("Lid-driven cavity, residuals of the steady equations\n"
                 rf"$\mathrm{{CFL}}={float(residual_cases[0]['CFL']):g}$, finest grid for each $Re$",
                 fontsize=11, fontweight="normal", linespacing=1.4)
    output_path = PLOTS_DIR / "cavity_residuals.pdf"
    fig.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.05)
    print(f"Saved figure to {output_path}")
    plt.close(fig)


def main():
    """Create cavity figures from the saved run matrix."""
    PLOTS_DIR.mkdir(exist_ok=True)
    cases = load_cases()
    if not cases:
        raise FileNotFoundError("No cavity results found; run python3 -m src.run_cavity first")

    for Re, group in sorted(cases.items()):
        finest = group[-1]
        print(f"Plotting Re={Re:g}: "
              f"N={','.join(str(int(case['N'])) for case in group)}; "
              f"finest run t={float(finest['time']):g}, converged={bool(finest['converged'])}")
        plot_velocity_fields(finest)
        plot_pressure(finest)
        plot_contours(finest)
        plot_centerlines(Re, group)
        print_comparison(Re, group)

    plot_steady_history(cases)
    plot_residuals(cases)


if __name__ == "__main__":
    main()
