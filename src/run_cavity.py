"""Run and save the steady lid-driven cavity cases."""

from pathlib import Path

import numpy as np

from src.grid import Grid2D
from src.linear_systems import factor_systems
from src.operators import convective_u, convective_v, divergence
from src.operators import laplace_u, laplace_v, pressure_from_phi
from src.solver import initialize_state, startup_heun, advance_ab2


# Grid study; N must be even so that the centerlines fall on stored velocity faces
REYNOLDS_NUMBERS = (100.0, 400.0, 1000.0)
# Grids for the final runs; use (16, 32) for quick checks
GRID_SIZES = (32, 64, 128, 256)

# The Ghia et al. tables use 129 x 129 points, which is 128 x 128 cells
BENCHMARK_N = 128

# Lid-based time step and steady-state stopping limits
CFL = 0.25
MAX_TIME = 200.0
STEADY_TOLERANCE = 1.0e-6
STEADY_STEPS_REQUIRED = 20


def residual_rms(u, v, phi, grid, dt, Re):
    """Return RMS steady momentum and continuity residuals."""
    pressure = pressure_from_phi(phi, grid, dt, Re)
    residual_u = (convective_u(u, v, grid)
                  - (pressure[:, 1:] - pressure[:, :-1]) / grid.dx
                  + laplace_u(u, grid) / Re)
    residual_v = (convective_v(u, v, grid)
                  - (pressure[1:, :] - pressure[:-1, :]) / grid.dy
                  + laplace_v(v, grid) / Re)
    continuity = divergence(u, v, grid)
    return (np.sqrt(np.mean(residual_u**2)), np.sqrt(np.mean(residual_v**2)),
            np.sqrt(np.mean(continuity**2)))


def is_complete(path):
    """Check whether a saved case already used the current run settings."""
    if not path.exists():
        return False
    with np.load(path) as data:
        return ("change_rate" in data and float(data["CFL"]) == CFL and float(data["max_time"]) == MAX_TIME
                and float(data["steady_tolerance"]) == STEADY_TOLERANCE)


def run_case(N, Re):
    """Advance one case to steady state or the maximum-time limit."""
    results_dir = Path(__file__).resolve().parents[1] / "results"
    results_dir.mkdir(exist_ok=True)
    output_path = results_dir / f"cavity_Re{Re:g}_N{N}.npz"
    if is_complete(output_path):
        print(f"Re={Re:g}, N={N}: already saved; delete {output_path.name} to run it again")
        return

    # Unit-square grid and fixed lid-based time step
    grid = Grid2D(nx=N, ny=N, lx=1.0, ly=1.0)
    dt = CFL * grid.dx
    max_steps = round(MAX_TIME / dt)
    if not np.isclose(max_steps * dt, MAX_TIME):
        raise ValueError("Maximum time must be an exact multiple of dt")
    progress_interval = max(1, max_steps // 10)

    u_n, v_n, phi_n = initialize_state(grid)
    factors = factor_systems(grid, dt, Re)
    u_n, v_n, phi_n, N_u_n, N_v_n, N_u_previous, N_v_previous = startup_heun(
        u_n, v_n, phi_n, grid, dt, Re)

    # Iteration and continuity histories include the startup state
    time_history = [dt]
    change_rate_history = [np.nan]
    divergence_history = [np.max(np.abs(divergence(u_n, v_n, grid)))]
    residual_u, residual_v, residual_continuity = residual_rms(u_n, v_n, phi_n, grid, dt, Re)
    residual_u_history = [residual_u]
    residual_v_history = [residual_v]
    residual_continuity_history = [residual_continuity]
    consecutive_steady_steps = 0
    steps_completed = 1

    for step in range(2, max_steps + 1):
        u_np1, v_np1, phi_np1, N_u_np1, N_v_np1 = advance_ab2(
            u_n, v_n, phi_n, N_u_n, N_v_n, N_u_previous, N_v_previous,
            grid, dt, Re, factors
        )
        if not np.all(np.isfinite(u_np1)) or not np.all(np.isfinite(v_np1)):
            raise FloatingPointError(f"Nonfinite velocity for Re={Re:g}, N={N}, t={step * dt:g}")

        # Maximum |du/dt| and |dv/dt| do not depend on the time step, unlike the change per step
        u_change = np.max(np.abs(u_np1[grid.u_physical] - u_n[grid.u_physical]))
        v_change = np.max(np.abs(v_np1[grid.v_physical] - v_n[grid.v_physical]))
        change_rate = max(u_change, v_change) / dt
        if change_rate < STEADY_TOLERANCE:
            consecutive_steady_steps += 1
        else:
            consecutive_steady_steps = 0

        u_n, v_n, phi_n = u_np1, v_np1, phi_np1
        N_u_previous, N_v_previous = N_u_n, N_v_n
        N_u_n, N_v_n = N_u_np1, N_v_np1
        time_history.append(step * dt)
        change_rate_history.append(change_rate)
        divergence_history.append(np.max(np.abs(divergence(u_n, v_n, grid))))
        residual_u, residual_v, residual_continuity = residual_rms(u_n, v_n, phi_n, grid, dt, Re)
        residual_u_history.append(residual_u)
        residual_v_history.append(residual_v)
        residual_continuity_history.append(residual_continuity)
        steps_completed = step

        if step % progress_interval == 0:
            print(f"  Re={Re:g}, N={N}: {step}/{max_steps} steps, "
                  f"t={step * dt:g}, change rate={change_rate:.3e}", flush=True)

        if consecutive_steady_steps == STEADY_STEPS_REQUIRED:
            break

    converged = consecutive_steady_steps == STEADY_STEPS_REQUIRED
    time = steps_completed * dt
    max_divergence = np.max(np.abs(divergence(u_n, v_n, grid)))
    # Reconstruct pressure and retain only physical field values
    pressure = pressure_from_phi(phi_n, grid, dt, Re)

    np.savez_compressed(
        output_path,
        u=u_n[grid.u_physical],
        v=v_n[grid.v_physical],
        phi=phi_n[grid.phi_physical],
        pressure=pressure,
        x_primary=grid.x_primary,
        y_primary=grid.y_primary,
        x_dual=grid.x_dual,
        y_dual=grid.y_dual,
        Re=Re,
        N=N,
        CFL=CFL,
        dt=dt,
        time=time,
        steps=steps_completed,
        converged=converged,
        change_rate=change_rate,
        steady_tolerance=STEADY_TOLERANCE,
        steady_steps_required=STEADY_STEPS_REQUIRED,
        max_time=MAX_TIME,
        max_divergence=max_divergence,
        time_history=np.asarray(time_history),
        change_rate_history=np.asarray(change_rate_history),
        divergence_history=np.asarray(divergence_history),
        residual_u_history=np.asarray(residual_u_history),
        residual_v_history=np.asarray(residual_v_history),
        residual_continuity_history=np.asarray(residual_continuity_history),
    )

    print(f"Re={Re:g}, N={N}, CFL={CFL:g}")
    print(f"dx=dy={grid.dx:g}, dt={dt:g}, final time t={time:g}")
    print(f"Completed {steps_completed} steps; converged={converged}")
    print(f"Final change rate = {change_rate:.3e}; "
          f"maximum absolute divergence = {max_divergence:.3e}")
    print(f"Final RMS residuals: u={residual_u:.3e}, v={residual_v:.3e}, "
          f"continuity={residual_continuity:.3e}")
    print(f"Saved fields to {output_path}")


def run_study(Re, grid_sizes):
    """Run one Reynolds number on each requested grid size."""
    for N in grid_sizes:
        run_case(N, Re)


def main():
    """Run every Reynolds number on every grid size."""
    for Re in REYNOLDS_NUMBERS:
        run_study(Re, GRID_SIZES)


if __name__ == "__main__":
    main()
