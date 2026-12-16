"""Printed assembly and solve checks for the staggered-grid linear systems."""

import numpy as np

from src.grid import Grid2D
from src.operators import divergence, gradient_x, gradient_y
from src.linear_systems import (
    assemble_predictor_u,
    assemble_predictor_v,
    assemble_pressure_correction,
    solve_predictor_u,
    solve_predictor_v,
    solve_pressure_correction,
)


failures = []


def check_close(name, actual, expected, tolerance=1.0e-10):
    """Print the maximum difference and record failed comparisons."""
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    if actual.shape != expected.shape:
        print(f"FAIL: {name}; shape {actual.shape} != {expected.shape}")
        failures.append(name)
        return

    difference = np.abs(actual - expected)
    maximum = float(np.max(difference)) if difference.size else 0.0
    passed = np.all(np.isfinite(actual)) and maximum <= tolerance
    print(f"{'PASS' if passed else 'FAIL'}: {name}; max difference = {maximum:.3e}")
    if not passed:
        failures.append(name)


def make_inputs(grid, seed):
    """Create deterministic fields and boundary data for assembly checks."""
    rng = np.random.default_rng(seed)
    ny, nx = grid.ny, grid.nx
    return {
        "u_n": rng.normal(size=grid.u_padded_shape),
        "v_n": rng.normal(size=grid.v_padded_shape),
        "N_u_n": rng.normal(size=(ny, nx - 1)),
        "N_u_previous": rng.normal(size=(ny, nx - 1)),
        "N_v_n": rng.normal(size=(ny - 1, nx)),
        "N_v_previous": rng.normal(size=(ny - 1, nx)),
        "L_u_n": rng.normal(size=(ny, nx - 1)),
        "L_v_n": rng.normal(size=(ny - 1, nx)),
        "grad_phi_x_n": rng.normal(size=grid.u_padded_shape),
        "grad_phi_y_n": rng.normal(size=grid.v_padded_shape),
        "u_star": rng.normal(size=grid.u_padded_shape),
        "v_star": rng.normal(size=grid.v_padded_shape),
        "g_u_bottom": rng.normal(size=nx + 1),
        "g_u_top": rng.normal(size=nx + 1),
        "g_v_left": rng.normal(size=ny + 1),
        "g_v_right": rng.normal(size=ny + 1),
        "g_u_left": rng.normal(size=ny),
        "g_u_right": rng.normal(size=ny),
        "g_v_bottom": rng.normal(size=nx),
        "g_v_top": rng.normal(size=nx),
    }


def reference_predictor_u(grid, data, dt, Re, a, b):
    """Build the u-predictor system with the original row-wise equations."""
    ny, nx = grid.ny, grid.nx
    dx, dy = grid.dx, grid.dy
    nrows, ncols = grid.u_padded_shape
    matrix = np.zeros((nrows * ncols, nrows * ncols))
    rhs = np.zeros(nrows * ncols)

    def index(j, i):
        return j * ncols + i

    alpha_x = dt / (2 * Re * dx**2)
    alpha_y = dt / (2 * Re * dy**2)

    # Interior momentum rows
    for j_local in range(ny):
        j_padded = j_local + 1
        for i_local in range(nx - 1):
            i_padded = i_local + 1
            row = index(j_padded, i_padded)
            matrix[row, index(j_padded, i_padded)] = 1 + 2 * alpha_x + 2 * alpha_y
            matrix[row, index(j_padded, i_padded - 1)] = -alpha_x
            matrix[row, index(j_padded, i_padded + 1)] = -alpha_x
            matrix[row, index(j_padded - 1, i_padded)] = -alpha_y
            matrix[row, index(j_padded + 1, i_padded)] = -alpha_y
            rhs[row] = (data["u_n"][j_padded, i_padded]
                        + (dt / 2) * (3 * data["N_u_n"][j_local, i_local]
                                      - data["N_u_previous"][j_local, i_local])
                        + (dt / (2 * Re)) * data["L_u_n"][j_local, i_local])

    # Bottom and top ghost rows
    for i_padded in range(nx + 1):
        bottom = index(0, i_padded)
        top = index(ny + 1, i_padded)
        matrix[bottom, bottom] = a * dy + 2 * b
        matrix[bottom, index(1, i_padded)] = a * dy - 2 * b
        matrix[top, top] = a * dy + 2 * b
        matrix[top, index(ny, i_padded)] = a * dy - 2 * b
        rhs[bottom] = (2 * dy * data["g_u_bottom"][i_padded]
                       + dt * ((a * dy + 2 * b) * data["grad_phi_x_n"][0, i_padded]
                               + (a * dy - 2 * b) * data["grad_phi_x_n"][1, i_padded]))
        rhs[top] = (2 * dy * data["g_u_top"][i_padded]
                    + dt * ((a * dy + 2 * b) * data["grad_phi_x_n"][ny + 1, i_padded]
                            + (a * dy - 2 * b) * data["grad_phi_x_n"][ny, i_padded]))

    # Left and right wall rows
    for j_local in range(ny):
        j_padded = j_local + 1
        left = index(j_padded, 0)
        right = index(j_padded, nx)
        matrix[left, left] = 2 * dx * a + 3 * b
        matrix[left, index(j_padded, 1)] = -4 * b
        matrix[left, index(j_padded, 2)] = b
        matrix[right, right] = 2 * dx * a + 3 * b
        matrix[right, index(j_padded, nx - 1)] = -4 * b
        matrix[right, index(j_padded, nx - 2)] = b
        rhs[left] = (2 * dx * data["g_u_left"][j_local]
                     + dt * ((2 * dx * a + 3 * b) * data["grad_phi_x_n"][j_padded, 0]
                             - 4 * b * data["grad_phi_x_n"][j_padded, 1]
                             + b * data["grad_phi_x_n"][j_padded, 2]))
        rhs[right] = (2 * dx * data["g_u_right"][j_local]
                      + dt * ((2 * dx * a + 3 * b) * data["grad_phi_x_n"][j_padded, nx]
                              - 4 * b * data["grad_phi_x_n"][j_padded, nx - 1]
                              + b * data["grad_phi_x_n"][j_padded, nx - 2]))

    return matrix, rhs


def reference_predictor_v(grid, data, dt, Re, a, b):
    """Build the v-predictor system with the original row-wise equations."""
    ny, nx = grid.ny, grid.nx
    dx, dy = grid.dx, grid.dy
    nrows, ncols = grid.v_padded_shape
    matrix = np.zeros((nrows * ncols, nrows * ncols))
    rhs = np.zeros(nrows * ncols)

    def index(j, i):
        return j * ncols + i

    alpha_x = dt / (2 * Re * dx**2)
    alpha_y = dt / (2 * Re * dy**2)

    # Interior momentum rows
    for j_local in range(ny - 1):
        j_padded = j_local + 1
        for i_local in range(nx):
            i_padded = i_local + 1
            row = index(j_padded, i_padded)
            matrix[row, index(j_padded, i_padded)] = 1 + 2 * alpha_x + 2 * alpha_y
            matrix[row, index(j_padded, i_padded - 1)] = -alpha_x
            matrix[row, index(j_padded, i_padded + 1)] = -alpha_x
            matrix[row, index(j_padded - 1, i_padded)] = -alpha_y
            matrix[row, index(j_padded + 1, i_padded)] = -alpha_y
            rhs[row] = (data["v_n"][j_padded, i_padded]
                        + (dt / 2) * (3 * data["N_v_n"][j_local, i_local]
                                      - data["N_v_previous"][j_local, i_local])
                        + (dt / (2 * Re)) * data["L_v_n"][j_local, i_local])

    # Left and right ghost rows
    for j_padded in range(ny + 1):
        left = index(j_padded, 0)
        right = index(j_padded, nx + 1)
        matrix[left, left] = a * dx + 2 * b
        matrix[left, index(j_padded, 1)] = a * dx - 2 * b
        matrix[right, right] = a * dx + 2 * b
        matrix[right, index(j_padded, nx)] = a * dx - 2 * b
        rhs[left] = (2 * dx * data["g_v_left"][j_padded]
                     + dt * ((a * dx + 2 * b) * data["grad_phi_y_n"][j_padded, 0]
                             + (a * dx - 2 * b) * data["grad_phi_y_n"][j_padded, 1]))
        rhs[right] = (2 * dx * data["g_v_right"][j_padded]
                      + dt * ((a * dx + 2 * b) * data["grad_phi_y_n"][j_padded, nx + 1]
                              + (a * dx - 2 * b) * data["grad_phi_y_n"][j_padded, nx]))

    # Bottom and top wall rows
    wall_coefficient = 2 * dy * a + 3 * b
    for i_local in range(nx):
        i_padded = i_local + 1
        bottom = index(0, i_padded)
        top = index(ny, i_padded)
        matrix[bottom, bottom] = wall_coefficient
        matrix[bottom, index(1, i_padded)] = -4 * b
        matrix[bottom, index(2, i_padded)] = b
        matrix[top, top] = wall_coefficient
        matrix[top, index(ny - 1, i_padded)] = -4 * b
        matrix[top, index(ny - 2, i_padded)] = b
        rhs[bottom] = (2 * dy * data["g_v_bottom"][i_local]
                       + dt * (wall_coefficient * data["grad_phi_y_n"][0, i_padded]
                               - 4 * b * data["grad_phi_y_n"][1, i_padded]
                               + b * data["grad_phi_y_n"][2, i_padded]))
        rhs[top] = (2 * dy * data["g_v_top"][i_local]
                    + dt * (wall_coefficient * data["grad_phi_y_n"][ny, i_padded]
                            - 4 * b * data["grad_phi_y_n"][ny - 1, i_padded]
                            + b * data["grad_phi_y_n"][ny - 2, i_padded]))

    return matrix, rhs


def reference_pressure_correction(grid, data, dt, a, b):
    """Build the pressure-correction system with the original row-wise equations."""
    ny, nx = grid.ny, grid.nx
    dx, dy = grid.dx, grid.dy
    nrows, ncols = grid.phi_padded_shape
    matrix = np.zeros((nrows * ncols, nrows * ncols))
    rhs = np.zeros(nrows * ncols)

    def index(j, i):
        return j * ncols + i

    divergence_star = divergence(data["u_star"], data["v_star"], grid)

    # Interior Poisson rows
    for j_local in range(ny):
        j_padded = j_local + 1
        for i_local in range(nx):
            i_padded = i_local + 1
            row = index(j_padded, i_padded)
            matrix[row, index(j_padded, i_padded)] = -2 * dt * (1 / dx**2 + 1 / dy**2)
            matrix[row, index(j_padded, i_padded - 1)] = dt / dx**2
            matrix[row, index(j_padded, i_padded + 1)] = dt / dx**2
            matrix[row, index(j_padded - 1, i_padded)] = dt / dy**2
            matrix[row, index(j_padded + 1, i_padded)] = dt / dy**2
            rhs[row] = divergence_star[j_local, i_local]

    # Bottom and top pressure-correction ghost rows
    for i_local in range(nx):
        i_padded = i_local + 1
        bottom = index(0, i_padded)
        top = index(ny + 1, i_padded)
        matrix[bottom, bottom] = -(2 * dy * a + 3 * b)
        matrix[bottom, index(1, i_padded)] = 2 * dy * a + 7 * b
        matrix[bottom, index(2, i_padded)] = -5 * b
        matrix[bottom, index(3, i_padded)] = b
        matrix[top, top] = -(2 * dy * a + 3 * b)
        matrix[top, index(ny, i_padded)] = 2 * dy * a + 7 * b
        matrix[top, index(ny - 1, i_padded)] = -5 * b
        matrix[top, index(ny - 2, i_padded)] = b
        rhs[bottom] = (-2 * dy**2 / dt * data["g_v_bottom"][i_local]
                       + dy / dt * ((2 * dy * a + 3 * b) * data["v_star"][0, i_padded]
                                    - 4 * b * data["v_star"][1, i_padded]
                                    + b * data["v_star"][2, i_padded]))
        rhs[top] = (2 * dy**2 / dt * data["g_v_top"][i_local]
                    - dy / dt * ((2 * dy * a + 3 * b) * data["v_star"][ny, i_padded]
                                 - 4 * b * data["v_star"][ny - 1, i_padded]
                                 + b * data["v_star"][ny - 2, i_padded]))

    # Left and right pressure-correction ghost rows
    for j_local in range(ny):
        j_padded = j_local + 1
        left = index(j_padded, 0)
        right = index(j_padded, nx + 1)
        matrix[left, left] = -(2 * dx * a + 3 * b)
        matrix[left, index(j_padded, 1)] = 2 * dx * a + 7 * b
        matrix[left, index(j_padded, 2)] = -5 * b
        matrix[left, index(j_padded, 3)] = b
        matrix[right, right] = -(2 * dx * a + 3 * b)
        matrix[right, index(j_padded, nx)] = 2 * dx * a + 7 * b
        matrix[right, index(j_padded, nx - 1)] = -5 * b
        matrix[right, index(j_padded, nx - 2)] = b
        rhs[left] = (-2 * dx**2 / dt * data["g_u_left"][j_local]
                     + dx / dt * ((2 * dx * a + 3 * b) * data["u_star"][j_padded, 0]
                                  - 4 * b * data["u_star"][j_padded, 1]
                                  + b * data["u_star"][j_padded, 2]))
        rhs[right] = (2 * dx**2 / dt * data["g_u_right"][j_local]
                      - dx / dt * ((2 * dx * a + 3 * b) * data["u_star"][j_padded, nx]
                                   - 4 * b * data["u_star"][j_padded, nx - 1]
                                   + b * data["u_star"][j_padded, nx - 2]))

    # Corner equations and pressure reference
    for j_padded in (0, ny + 1):
        for i_padded in (0, nx + 1):
            corner = index(j_padded, i_padded)
            matrix[corner, corner] = 1

    reference_row = index(1, 1)
    matrix[reference_row, :] = 0
    matrix[reference_row, reference_row] = 1
    rhs[reference_row] = 0

    return matrix, rhs


def test_assembly(grid, data, dt, Re, a, b, label):
    """Compare sparse assembly with the row-wise reference systems."""
    print(f"\n{label}: a={a}, b={b}")

    # Assemble and compare the u-predictor system
    A_u, rhs_u = assemble_predictor_u(
        data["u_n"], data["N_u_n"], data["N_u_previous"], data["L_u_n"],
        data["grad_phi_x_n"], grid, dt, Re,
        data["g_u_bottom"], data["g_u_top"], data["g_u_left"], data["g_u_right"],
        a=a, b=b,
    )
    expected_A_u, expected_rhs_u = reference_predictor_u(grid, data, dt, Re, a, b)
    check_close("u predictor matrix", A_u.toarray(), expected_A_u)
    check_close("u predictor right-hand side", rhs_u, expected_rhs_u)
    check_close("u predictor stored nonzeros", A_u.nnz, np.count_nonzero(expected_A_u))

    # Assemble and compare the v-predictor system
    A_v, rhs_v = assemble_predictor_v(
        data["v_n"], data["N_v_n"], data["N_v_previous"], data["L_v_n"],
        data["grad_phi_y_n"], grid, dt, Re,
        data["g_v_left"], data["g_v_right"], data["g_v_bottom"], data["g_v_top"],
        a=a, b=b,
    )
    expected_A_v, expected_rhs_v = reference_predictor_v(grid, data, dt, Re, a, b)
    check_close("v predictor matrix", A_v.toarray(), expected_A_v)
    check_close("v predictor right-hand side", rhs_v, expected_rhs_v)
    check_close("v predictor stored nonzeros", A_v.nnz, np.count_nonzero(expected_A_v))

    # Assemble and compare the pressure-correction system
    A_phi, rhs_phi = assemble_pressure_correction(
        data["u_star"], data["v_star"], grid, dt,
        data["g_u_left"], data["g_u_right"], data["g_v_bottom"], data["g_v_top"],
        a=a, b=b,
    )
    expected_A_phi, expected_rhs_phi = reference_pressure_correction(grid, data, dt, a, b)
    check_close("pressure-correction matrix", A_phi.toarray(), expected_A_phi)
    check_close("pressure-correction right-hand side", rhs_phi, expected_rhs_phi)
    check_close("pressure-correction stored nonzeros", A_phi.nnz, np.count_nonzero(expected_A_phi))

    return A_u, rhs_u, A_v, rhs_v, A_phi, rhs_phi


def test_solvers(grid, systems):
    """Check sparse solve results against their assembled right-hand sides."""
    print("\nSparse solve residuals")
    A_u, rhs_u, A_v, rhs_v, A_phi, rhs_phi = systems

    # Solve each assembled system
    u_star = solve_predictor_u(A_u, rhs_u, grid)
    v_star = solve_predictor_v(A_v, rhs_v, grid)
    phi_np1 = solve_pressure_correction(A_phi, rhs_phi, grid)

    # Check field shapes and linear residuals
    check_close("solved u shape", u_star.shape, grid.u_padded_shape)
    check_close("solved v shape", v_star.shape, grid.v_padded_shape)
    check_close("solved phi shape", phi_np1.shape, grid.phi_padded_shape)
    check_close("u predictor linear residual", A_u @ u_star.ravel(), rhs_u, tolerance=1.0e-9)
    check_close("v predictor linear residual", A_v @ v_star.ravel(), rhs_v, tolerance=1.0e-9)
    check_close("pressure-correction linear residual",
                A_phi @ phi_np1.ravel(), rhs_phi, tolerance=1.0e-9)


def test_projected_walls(grid, data, dt):
    """Check what the projection is for: the prescribed wall velocity and continuity."""
    print("\nProjected velocity at the walls")
    dx, dy = grid.dx, grid.dy
    u_star, v_star = data["u_star"], data["v_star"]
    through_flow = (data["g_u_left"], data["g_u_left"], data["g_v_bottom"], data["g_v_bottom"])
    robin = (data["g_u_left"], data["g_u_right"], data["g_v_bottom"], data["g_v_top"])

    for label, a, b, walls in (("no-slip", 1.0, 0.0, (0.0, 0.0, 0.0, 0.0)),
                               ("balanced through-flow", 1.0, 0.0, through_flow),
                               ("Robin", 1.3, 0.17, robin)):
        A_phi, rhs_phi = assemble_pressure_correction(u_star, v_star, grid, dt, *walls, a=a, b=b)
        phi = solve_pressure_correction(A_phi, rhs_phi, grid)
        u = u_star - dt * gradient_x(phi, grid)
        v = v_star - dt * gradient_y(phi, grid)

        # One-sided outward derivative, written from the wall inward on all four sides
        sides = (("left u", u[1:-1, :3].T, dx), ("right u", u[1:-1, :-4:-1].T, dx),
                 ("bottom v", v[:3, 1:-1], dy), ("top v", v[:-4:-1, 1:-1], dy))
        for (name, (w0, w1, w2), h), g in zip(sides, walls):
            check_close(f"{label}, {name} wall condition",
                        a * w0 + b * (3 * w0 - 4 * w1 + w2) / (2 * h),
                        np.broadcast_to(g, w0.shape), tolerance=1.0e-9)
        if b == 0:
            check_close(f"{label}, divergence", divergence(u, v, grid),
                        np.zeros(grid.phi_shape), tolerance=1.0e-9)


def main():
    """Run sparse assembly comparisons and linear-solve checks."""
    failures.clear()

    # Unit-square grid and deterministic data
    grid = Grid2D(nx=5, ny=5, lx=1.0, ly=1.0)
    dt = 0.01
    Re = 100.0
    data = make_inputs(grid, seed=2026)
    print(f"Linear-system test grid: nx={grid.nx}, ny={grid.ny}, dx={grid.dx}, dy={grid.dy}")

    # General Robin, Dirichlet, and Neumann parameter cases
    systems = test_assembly(grid, data, dt, Re, a=1.3, b=0.17, label="General Robin case")
    test_assembly(grid, data, dt, Re, a=1.0, b=0.0, label="Dirichlet limit")
    test_assembly(grid, data, dt, Re, a=0.0, b=1.0, label="Neumann limit")
    test_solvers(grid, systems)
    test_projected_walls(grid, data, dt)

    # Summary
    print()
    if failures:
        print(f"{len(failures)} linear-system check(s) failed:")
        for name in failures:
            print(f"    {name}")
        raise AssertionError("Linear-system checks failed")
    print("All linear-system checks passed.")


if __name__ == "__main__":
    main()
