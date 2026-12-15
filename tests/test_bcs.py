"""Printed residual checks for the staggered-grid boundary conditions."""

import numpy as np

from src.boundary_conditions import (
    apply_phi_ghost_bcs,
    apply_predictor_ghost_bcs,
    apply_predictor_wall_bcs,
    apply_velocity_ghost_bcs,
    apply_velocity_wall_bcs,
)
from src.grid import Grid2D
from src.operators import gradient_x, gradient_y


failures = []


def check_residual(name, residual, tolerance=1.0e-10):
    """Print the maximum absolute residual and record failures."""
    residual = np.asarray(residual)
    maximum = float(np.max(np.abs(residual)))
    passed = np.all(np.isfinite(residual)) and maximum <= tolerance
    print(f"{'PASS' if passed else 'FAIL'}: {name}; max residual = {maximum:.3e}")
    if not passed:
        failures.append(name)


def check_unchanged(name, actual, original):
    """Check that a boundary update leaves non-target values unchanged."""
    difference = np.asarray(actual) - np.asarray(original)
    check_residual(name, difference)


def random_fields(grid, seed):
    """Create deterministic padded fields for boundary-equation checks."""
    rng = np.random.default_rng(seed)
    u = rng.normal(size=grid.u_padded_shape)
    v = rng.normal(size=grid.v_padded_shape)
    phi = rng.normal(size=grid.phi_padded_shape)
    return u, v, phi


def boundary_data(grid):
    """Create distinct boundary data at each staggered wall location."""
    return {
        "g_u_bottom": np.linspace(-0.3, 0.4, grid.nx + 1),
        "g_u_top": np.linspace(0.2, 0.8, grid.nx + 1),
        "g_v_left": np.linspace(-0.5, 0.1, grid.ny + 1),
        "g_v_right": np.linspace(0.3, 0.9, grid.ny + 1),
        "g_u_left": np.linspace(-0.2, 0.5, grid.ny),
        "g_u_right": np.linspace(0.1, 0.7, grid.ny),
        "g_v_bottom": np.linspace(-0.4, 0.2, grid.nx),
        "g_v_top": np.linspace(0.25, 0.75, grid.nx),
    }


def test_velocity_ghost_bcs(grid, a, b, data, seed):
    """Check Eq. (17.223) on all four velocity ghost boundaries."""
    # Test fields
    u, v, _ = random_fields(grid, seed)
    u_original = u.copy()
    v_original = v.copy()

    # Apply velocity ghost updates
    apply_velocity_ghost_bcs(
        u, v, grid, a=a, b=b,
        g_u_bottom=data["g_u_bottom"], g_u_top=data["g_u_top"],
        g_v_left=data["g_v_left"], g_v_right=data["g_v_right"],
    )

    # Check ghost-boundary equations
    dx, dy = grid.dx, grid.dy
    check_residual(
        "Eq. (17.223), u bottom ghost",
        (a * dy + 2 * b) * u[0, :] + (a * dy - 2 * b) * u[1, :]
        - 2 * dy * data["g_u_bottom"],
    )
    check_residual(
        "Eq. (17.223), u top ghost",
        (a * dy + 2 * b) * u[-1, :] + (a * dy - 2 * b) * u[-2, :]
        - 2 * dy * data["g_u_top"],
    )
    check_residual(
        "Eq. (17.223), v left ghost",
        (a * dx + 2 * b) * v[:, 0] + (a * dx - 2 * b) * v[:, 1]
        - 2 * dx * data["g_v_left"],
    )
    check_residual(
        "Eq. (17.223), v right ghost",
        (a * dx + 2 * b) * v[:, -1] + (a * dx - 2 * b) * v[:, -2]
        - 2 * dx * data["g_v_right"],
    )
    # Check unchanged physical values
    check_unchanged("u physical values unchanged by ghost update", u[1:-1, :], u_original[1:-1, :])
    check_unchanged("v physical values unchanged by ghost update", v[:, 1:-1], v_original[:, 1:-1])


def test_predictor_ghost_bcs(grid, a, b, data, dt, seed):
    """Check Eq. (17.225) on all four predictor ghost boundaries."""
    # Test fields and pressure-correction gradients
    u_star, v_star, phi_n = random_fields(grid, seed)
    u_original = u_star.copy()
    v_original = v_star.copy()
    grad_phi_x = gradient_x(phi_n, grid)
    grad_phi_y = gradient_y(phi_n, grid)

    # Apply predictor ghost updates
    apply_predictor_ghost_bcs(
        u_star, v_star, phi_n, dt, grid, a=a, b=b,
        g_u_bottom=data["g_u_bottom"], g_u_top=data["g_u_top"],
        g_v_left=data["g_v_left"], g_v_right=data["g_v_right"],
    )

    # Check predictor ghost equations
    dx, dy = grid.dx, grid.dy
    check_residual(
        "Eq. (17.225), u bottom predictor ghost",
        (a * dy + 2 * b) * u_star[0, :] + (a * dy - 2 * b) * u_star[1, :]
        - 2 * dy * data["g_u_bottom"]
        - dt * ((a * dy + 2 * b) * grad_phi_x[0, :]
                + (a * dy - 2 * b) * grad_phi_x[1, :]),
    )
    check_residual(
        "Eq. (17.225), u top predictor ghost",
        (a * dy + 2 * b) * u_star[-1, :] + (a * dy - 2 * b) * u_star[-2, :]
        - 2 * dy * data["g_u_top"]
        - dt * ((a * dy + 2 * b) * grad_phi_x[-1, :]
                + (a * dy - 2 * b) * grad_phi_x[-2, :]),
    )
    check_residual(
        "Eq. (17.225), v left predictor ghost",
        (a * dx + 2 * b) * v_star[:, 0] + (a * dx - 2 * b) * v_star[:, 1]
        - 2 * dx * data["g_v_left"]
        - dt * ((a * dx + 2 * b) * grad_phi_y[:, 0]
                + (a * dx - 2 * b) * grad_phi_y[:, 1]),
    )
    check_residual(
        "Eq. (17.225), v right predictor ghost",
        (a * dx + 2 * b) * v_star[:, -1] + (a * dx - 2 * b) * v_star[:, -2]
        - 2 * dx * data["g_v_right"]
        - dt * ((a * dx + 2 * b) * grad_phi_y[:, -1]
                + (a * dx - 2 * b) * grad_phi_y[:, -2]),
    )
    # Check unchanged physical values
    check_unchanged("u predictor physical values unchanged by ghost update",
                    u_star[1:-1, :], u_original[1:-1, :])
    check_unchanged("v predictor physical values unchanged by ghost update",
                    v_star[:, 1:-1], v_original[:, 1:-1])


def test_velocity_wall_bcs(grid, a, b, data, seed):
    """Check Eq. (17.229) on all four velocity wall boundaries."""
    # Test fields
    u, v, _ = random_fields(grid, seed)
    u_original = u.copy()
    v_original = v.copy()

    # Apply velocity wall updates
    apply_velocity_wall_bcs(
        u, v, grid, a=a, b=b,
        g_u_left=data["g_u_left"], g_u_right=data["g_u_right"],
        g_v_bottom=data["g_v_bottom"], g_v_top=data["g_v_top"],
    )

    # Check wall equations
    dx, dy = grid.dx, grid.dy
    check_residual(
        "Eq. (17.229), u left wall",
        (2 * dx * a + 3 * b) * u[1:-1, 0] - 4 * b * u[1:-1, 1]
        + b * u[1:-1, 2] - 2 * dx * data["g_u_left"],
    )
    check_residual(
        "Eq. (17.229), u right wall",
        (2 * dx * a + 3 * b) * u[1:-1, -1] - 4 * b * u[1:-1, -2]
        + b * u[1:-1, -3] - 2 * dx * data["g_u_right"],
    )
    check_residual(
        "Eq. (17.229), v bottom wall",
        (2 * dy * a + 3 * b) * v[0, 1:-1] - 4 * b * v[1, 1:-1]
        + b * v[2, 1:-1] - 2 * dy * data["g_v_bottom"],
    )
    check_residual(
        "Eq. (17.229), v top wall",
        (2 * dy * a + 3 * b) * v[-1, 1:-1] - 4 * b * v[-2, 1:-1]
        + b * v[-3, 1:-1] - 2 * dy * data["g_v_top"],
    )
    # Check unchanged non-wall values
    check_unchanged("u non-wall values unchanged by wall update",
                    u[1:-1, 1:-1], u_original[1:-1, 1:-1])
    check_unchanged("v non-wall values unchanged by wall update",
                    v[1:-1, 1:-1], v_original[1:-1, 1:-1])


def test_predictor_wall_bcs(grid, a, b, data, dt, seed):
    """Check Eq. (17.231) on all four predictor wall boundaries."""
    # Test fields and pressure-correction gradients
    u_star, v_star, phi_n = random_fields(grid, seed)
    u_original = u_star.copy()
    v_original = v_star.copy()
    grad_phi_x = gradient_x(phi_n, grid)
    grad_phi_y = gradient_y(phi_n, grid)

    # Apply predictor wall updates
    apply_predictor_wall_bcs(
        u_star, v_star, phi_n, dt, grid, a=a, b=b,
        g_u_left=data["g_u_left"], g_u_right=data["g_u_right"],
        g_v_bottom=data["g_v_bottom"], g_v_top=data["g_v_top"],
    )

    # Check predictor wall equations
    dx, dy = grid.dx, grid.dy
    check_residual(
        "Eq. (17.231), u left predictor wall",
        (2 * dx * a + 3 * b) * u_star[1:-1, 0] - 4 * b * u_star[1:-1, 1]
        + b * u_star[1:-1, 2] - 2 * dx * data["g_u_left"]
        - dt * ((2 * dx * a + 3 * b) * grad_phi_x[1:-1, 0]
                - 4 * b * grad_phi_x[1:-1, 1]
                + b * grad_phi_x[1:-1, 2]),
    )
    check_residual(
        "Eq. (17.231), u right predictor wall",
        (2 * dx * a + 3 * b) * u_star[1:-1, -1] - 4 * b * u_star[1:-1, -2]
        + b * u_star[1:-1, -3] - 2 * dx * data["g_u_right"]
        - dt * ((2 * dx * a + 3 * b) * grad_phi_x[1:-1, -1]
                - 4 * b * grad_phi_x[1:-1, -2]
                + b * grad_phi_x[1:-1, -3]),
    )
    check_residual(
        "Eq. (17.231), v bottom predictor wall",
        (2 * dy * a + 3 * b) * v_star[0, 1:-1] - 4 * b * v_star[1, 1:-1]
        + b * v_star[2, 1:-1] - 2 * dy * data["g_v_bottom"]
        - dt * ((2 * dy * a + 3 * b) * grad_phi_y[0, 1:-1]
                - 4 * b * grad_phi_y[1, 1:-1]
                + b * grad_phi_y[2, 1:-1]),
    )
    check_residual(
        "Eq. (17.231), v top predictor wall",
        (2 * dy * a + 3 * b) * v_star[-1, 1:-1] - 4 * b * v_star[-2, 1:-1]
        + b * v_star[-3, 1:-1] - 2 * dy * data["g_v_top"]
        - dt * ((2 * dy * a + 3 * b) * grad_phi_y[-1, 1:-1]
                - 4 * b * grad_phi_y[-2, 1:-1]
                + b * grad_phi_y[-3, 1:-1]),
    )
    # Check unchanged non-wall values
    check_unchanged("u predictor non-wall values unchanged by wall update",
                    u_star[1:-1, 1:-1], u_original[1:-1, 1:-1])
    check_unchanged("v predictor non-wall values unchanged by wall update",
                    v_star[1:-1, 1:-1], v_original[1:-1, 1:-1])


def test_phi_ghost_bcs(grid, a, b, data, dt, seed):
    """Check Eq. (17.238) on all four pressure-correction ghost boundaries."""
    # Test fields
    u_star, v_star, phi_np1 = random_fields(grid, seed)
    phi_original = phi_np1.copy()

    # Apply pressure-correction ghost updates
    apply_phi_ghost_bcs(
        phi_np1, u_star, v_star, dt, grid, a=a, b=b,
        g_u_left=data["g_u_left"], g_u_right=data["g_u_right"],
        g_v_bottom=data["g_v_bottom"], g_v_top=data["g_v_top"],
    )

    # Check pressure-correction ghost equations
    dx, dy = grid.dx, grid.dy
    bottom_rhs = (-2 * dy**2 / dt * data["g_v_bottom"]
                  + dy / dt * ((2 * dy * a + 3 * b) * v_star[0, 1:-1]
                               - 4 * b * v_star[1, 1:-1]
                               + b * v_star[2, 1:-1]))
    check_residual(
        "Eq. (17.238), phi bottom ghost",
        -(2 * dy * a + 3 * b) * phi_np1[0, 1:-1]
        + (2 * dy * a + 7 * b) * phi_np1[1, 1:-1]
        - 5 * b * phi_np1[2, 1:-1] + b * phi_np1[3, 1:-1] - bottom_rhs,
    )
    top_rhs = (-2 * dy**2 / dt * data["g_v_top"]
               + dy / dt * ((2 * dy * a + 3 * b) * v_star[-1, 1:-1]
                            - 4 * b * v_star[-2, 1:-1]
                            + b * v_star[-3, 1:-1]))
    check_residual(
        "Eq. (17.238), phi top ghost",
        -(2 * dy * a + 3 * b) * phi_np1[-1, 1:-1]
        + (2 * dy * a + 7 * b) * phi_np1[-2, 1:-1]
        - 5 * b * phi_np1[-3, 1:-1] + b * phi_np1[-4, 1:-1] - top_rhs,
    )
    left_rhs = (-2 * dx**2 / dt * data["g_u_left"]
                + dx / dt * ((2 * dx * a + 3 * b) * u_star[1:-1, 0]
                             - 4 * b * u_star[1:-1, 1]
                             + b * u_star[1:-1, 2]))
    check_residual(
        "Eq. (17.238), phi left ghost",
        -(2 * dx * a + 3 * b) * phi_np1[1:-1, 0]
        + (2 * dx * a + 7 * b) * phi_np1[1:-1, 1]
        - 5 * b * phi_np1[1:-1, 2] + b * phi_np1[1:-1, 3] - left_rhs,
    )
    right_rhs = (-2 * dx**2 / dt * data["g_u_right"]
                 + dx / dt * ((2 * dx * a + 3 * b) * u_star[1:-1, -1]
                              - 4 * b * u_star[1:-1, -2]
                              + b * u_star[1:-1, -3]))
    check_residual(
        "Eq. (17.238), phi right ghost",
        -(2 * dx * a + 3 * b) * phi_np1[1:-1, -1]
        + (2 * dx * a + 7 * b) * phi_np1[1:-1, -2]
        - 5 * b * phi_np1[1:-1, -3] + b * phi_np1[1:-1, -4] - right_rhs,
    )
    # Check unchanged physical values and corners
    check_unchanged("phi physical values unchanged by ghost update",
                    phi_np1[1:-1, 1:-1], phi_original[1:-1, 1:-1])
    check_unchanged("phi corner ghosts unchanged by edge update",
                    phi_np1[[0, 0, -1, -1], [0, -1, 0, -1]],
                    phi_original[[0, 0, -1, -1], [0, -1, 0, -1]])


def run_case(grid, label, a, b, seed):
    """Run all boundary equations for one Robin-parameter pair."""
    print(f"\n{label}: a={a}, b={b}")
    dt = 0.037
    data = boundary_data(grid)
    test_velocity_ghost_bcs(grid, a, b, data, seed)
    test_predictor_ghost_bcs(grid, a, b, data, dt, seed + 1)
    test_velocity_wall_bcs(grid, a, b, data, seed + 2)
    test_predictor_wall_bcs(grid, a, b, data, dt, seed + 3)
    test_phi_ghost_bcs(grid, a, b, data, dt, seed + 4)


def main():
    """Run Robin, Dirichlet, and Neumann boundary-equation checks."""
    failures.clear()

    # Test grid
    grid = Grid2D(nx=6, ny=6, lx=1.0, ly=1.0)
    print(f"Boundary-condition test grid: nx={grid.nx}, ny={grid.ny}, "
          f"dx={grid.dx}, dy={grid.dy}")

    # Robin, Dirichlet, and Neumann cases
    run_case(grid, "General Robin case", a=1.3, b=0.17, seed=10)
    run_case(grid, "Dirichlet limit", a=1.0, b=0.0, seed=20)
    run_case(grid, "Neumann limit", a=0.0, b=1.0, seed=30)

    # Summary
    if failures:
        print(f"\n{len(failures)} boundary-condition check(s) failed:")
        for name in failures:
            print(f"  - {name}")
        raise SystemExit(1)
    print("\nAll boundary-condition checks passed.")


if __name__ == "__main__":
    main()
