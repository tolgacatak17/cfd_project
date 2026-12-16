"""Printed checks for the staggered-grid spatial operators."""

import numpy as np

from src.grid import Grid2D
from src.operators import (
    convective_u,
    convective_v,
    divergence,
    gradient_x,
    gradient_y,
    hat_velocities,
    laplace_phi,
    laplace_u,
    laplace_v,
    pressure_from_phi,
)


# Failure collection
failures = []


def show(value):
    """Format scalar and array values for terminal output."""
    # Consistent numeric formatting
    array = np.asarray(value)
    if array.ndim == 0:
        return str(array.item())
    return np.array2string(array, precision=6, suppress_small=True)


def check(name, actual, expected, atol=1.0e-10, rtol=1.0e-10):
    """Print a comparison and collect failed checks."""
    # Shape validation
    actual_array = np.asarray(actual)
    expected_array = np.asarray(expected)
    same_shape = actual_array.shape == expected_array.shape
    passed = same_shape and np.allclose(actual_array, expected_array, atol=atol, rtol=rtol)

    print(f"{'PASS' if passed else 'FAIL'}: {name}")
    print(f"    shape:    {actual_array.shape}")
    print(f"    actual:   {show(actual_array)}")
    print(f"    expected: {show(expected_array)}")

    if not passed:
        failures.append(name)


def rms_error(actual, expected):
    # RMS error
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(expected)) ** 2)))


def build_padded_fields(grid, u_function, v_function, phi_function):
    """Sample analytic fields at all padded staggered locations."""
    # Padded staggered coordinates in NumPy [j, i] order
    x_u, y_u = np.meshgrid(grid.x_primary, grid.y_dual_with_ghosts)
    x_v, y_v = np.meshgrid(grid.x_dual_with_ghosts, grid.y_primary)
    x_phi, y_phi = np.meshgrid(grid.x_dual_with_ghosts, grid.y_dual_with_ghosts)

    # Analytic values at physical and ghost locations
    u = u_function(x_u, y_u)
    v = v_function(x_v, y_v)
    phi = phi_function(x_phi, y_phi)

    return u, v, phi


def test_shapes(grid):
    """Check output locations and shapes on a unit-square, equal-spacing grid."""
    print("\nOperator output shapes")
    # Zero fields for shape checks
    u = np.zeros(grid.u_padded_shape)
    v = np.zeros(grid.v_padded_shape)
    phi = np.zeros(grid.phi_padded_shape)

    check("divergence shape", divergence(u, v, grid).shape, (grid.ny, grid.nx))
    check("gradient_x shape", gradient_x(phi, grid).shape, grid.u_padded_shape)
    check("gradient_y shape", gradient_y(phi, grid).shape, grid.v_padded_shape)
    check("laplace_phi shape", laplace_phi(phi, grid).shape, grid.phi_shape)
    check("laplace_u shape", laplace_u(u, grid).shape, (grid.ny, grid.nx - 1))
    check("laplace_v shape", laplace_v(v, grid).shape, (grid.ny - 1, grid.nx))

    u_hat, v_hat = hat_velocities(u, v, grid)
    check("u_hat shape", u_hat.shape, (grid.ny, grid.nx))
    check("v_hat shape", v_hat.shape, (grid.ny, grid.nx))
    check("convective_u shape", convective_u(u, v, grid).shape, (grid.ny, grid.nx - 1))
    check("convective_v shape", convective_v(u, v, grid).shape, (grid.ny - 1, grid.nx))


def test_linear_fields(grid):
    """Check first derivatives and interpolation with fields that are linear."""
    print("\nLinear-field checks")
    # Linear fields: exact first derivatives and midpoint averages
    u, v, phi = build_padded_fields(
        grid,
        lambda x, y: 2 * x + 3 * y,
        lambda x, y: 4 * x + 5 * y,
        lambda x, y: 2 * x + 3 * y,
    )

    x_phi, y_phi = np.meshgrid(grid.x_dual, grid.y_dual)
    u_hat, v_hat = hat_velocities(u, v, grid)

    check("divergence of linear velocity", divergence(u, v, grid),
          np.full(grid.phi_shape, 7.0))
    check("x-gradient of linear phi", gradient_x(phi, grid),
          np.full(grid.u_padded_shape, 2.0))
    check("y-gradient of linear phi", gradient_y(phi, grid),
          np.full(grid.v_padded_shape, 3.0))
    check("u interpolated to phi locations", u_hat, 2 * x_phi + 3 * y_phi)
    check("v interpolated to phi locations", v_hat, 4 * x_phi + 5 * y_phi)


def test_quadratic_fields(grid):
    """Check second derivatives and convection for quadratic fields."""
    print("\nQuadratic-field checks")
    # Quadratic fields: exact second derivatives and interpolation offsets
    u, v, phi = build_padded_fields(
        grid,
        lambda x, y: x**2 + 2 * y**2,
        lambda x, y: 3 * x**2 + 4 * y**2,
        lambda x, y: 5 * x**2 + 6 * y**2,
    )

    x_phi, y_phi = np.meshgrid(grid.x_dual, grid.y_dual)
    expected_divergence = 2 * x_phi + 8 * y_phi
    x_u, y_u = np.meshgrid(grid.x_primary, grid.y_dual_with_ghosts)
    x_v, y_v = np.meshgrid(grid.x_dual_with_ghosts, grid.y_primary)
    expected_gradient_x = 10 * x_u
    expected_gradient_y = 12 * y_v

    check("divergence of quadratic velocity", divergence(u, v, grid), expected_divergence)
    check("x-gradient of quadratic phi", gradient_x(phi, grid), expected_gradient_x)
    check("y-gradient of quadratic phi", gradient_y(phi, grid), expected_gradient_y)
    check("laplacian of quadratic phi", laplace_phi(phi, grid),
          np.full(grid.phi_shape, 22.0))
    check("laplacian of quadratic u", laplace_u(u, grid),
          np.full((grid.ny, grid.nx - 1), 6.0))
    check("laplacian of quadratic v", laplace_v(v, grid),
          np.full((grid.ny - 1, grid.nx), 14.0))

    x_u = grid.x_primary[1:-1][None, :]
    y_u = grid.y_dual[:, None]
    u_at_u = x_u**2 + 2 * y_u**2
    v_at_u = 3 * x_u**2 + 4 * y_u**2 + 3 * grid.dx**2 / 4 + grid.dy**2
    expected_convective_u = -(u_at_u * 2 * x_u + v_at_u * 4 * y_u)

    x_v = grid.x_dual[None, :]
    y_v = grid.y_primary[1:-1][:, None]
    u_at_v = x_v**2 + 2 * y_v**2 + grid.dx**2 / 4 + grid.dy**2 / 2
    v_at_v = 3 * x_v**2 + 4 * y_v**2
    expected_convective_v = -(u_at_v * 6 * x_v + v_at_v * 8 * y_v)

    check("convective_u of quadratic velocity", convective_u(u, v, grid),
          expected_convective_u)
    check("convective_v of quadratic velocity", convective_v(u, v, grid),
          expected_convective_v)


def test_pressure(grid):
    """Check Eq. (17.196) with a cubic field, whose discrete Laplacian is exact."""
    print("\nPressure recovered from phi")
    dt, Re = 0.1, 2.0
    _, _, phi = build_padded_fields(
        grid,
        lambda x, y: 0 * x,
        lambda x, y: 0 * x,
        lambda x, y: x**3 + y**3,
    )
    x_phi, y_phi = np.meshgrid(grid.x_dual, grid.y_dual)
    expected = x_phi**3 + y_phi**3 - dt / (2 * Re) * 6 * (x_phi + y_phi)

    check("zero-mean pressure of cubic phi", pressure_from_phi(phi, grid, dt, Re),
          expected - expected.mean())


def smooth_errors(nx, ny):
    """Return RMS errors for smooth manufactured fields at the requested resolution."""
    # Smooth manufactured fields
    lx = 1.0
    ly = 1.0
    grid = Grid2D(nx=nx, ny=ny, lx=lx, ly=ly)
    ax = np.pi / lx
    by = np.pi / ly

    # Manufactured velocity pair
    u_function = lambda x, y: np.sin(ax * x) * np.cos(by * y)
    v_function = lambda x, y: np.cos(ax * x) * np.sin(by * y)
    phi_function = lambda x, y: np.sin(ax * x) * np.sin(by * y)
    u, v, phi = build_padded_fields(grid, u_function, v_function, phi_function)

    # Operator output coordinates
    x_phi, y_phi = np.meshgrid(grid.x_dual, grid.y_dual)
    x_gx, y_gx = np.meshgrid(grid.x_primary, grid.y_dual)
    x_gy, y_gy = np.meshgrid(grid.x_dual, grid.y_primary)
    x_lphi, y_lphi = np.meshgrid(grid.x_dual, grid.y_dual)
    x_lu, y_lu = np.meshgrid(grid.x_primary[1:-1], grid.y_dual)
    x_lv, y_lv = np.meshgrid(grid.x_dual, grid.y_primary[1:-1])

    u_hat, v_hat = hat_velocities(u, v, grid)
    exact_u_hat = u_function(x_phi, y_phi)
    exact_v_hat = v_function(x_phi, y_phi)

    # Analytic derivatives
    exact_divergence = (ax + by) * np.cos(ax * x_phi) * np.cos(by * y_phi)
    exact_gradient_x = ax * np.cos(ax * x_gx) * np.sin(by * y_gx)
    exact_gradient_y = by * np.sin(ax * x_gy) * np.cos(by * y_gy)
    exact_laplace_phi = -(ax**2 + by**2) * phi_function(x_lphi, y_lphi)
    exact_laplace_u = -(ax**2 + by**2) * u_function(x_lu, y_lu)
    exact_laplace_v = -(ax**2 + by**2) * v_function(x_lv, y_lv)

    # Analytic convection
    u_u = u_function(x_lu, y_lu)
    ux_u = ax * np.cos(ax * x_lu) * np.cos(by * y_lu)
    uy_u = -by * np.sin(ax * x_lu) * np.sin(by * y_lu)
    v_u = v_function(x_lu, y_lu)
    exact_convective_u = -(u_u * ux_u + v_u * uy_u)

    u_v = u_function(x_lv, y_lv)
    vx_v = -ax * np.sin(ax * x_lv) * np.sin(by * y_lv)
    vy_v = by * np.cos(ax * x_lv) * np.cos(by * y_lv)
    v_v = v_function(x_lv, y_lv)
    exact_convective_v = -(u_v * vx_v + v_v * vy_v)

    # Operator and analytic-result pairs
    results = {
        "u_hat": (u_hat, exact_u_hat),
        "v_hat": (v_hat, exact_v_hat),
        "divergence": (divergence(u, v, grid), exact_divergence),
        "gradient_x": (gradient_x(phi, grid)[1:-1, :], exact_gradient_x),
        "gradient_y": (gradient_y(phi, grid)[:, 1:-1], exact_gradient_y),
        "laplace_phi": (laplace_phi(phi, grid), exact_laplace_phi),
        "laplace_u": (laplace_u(u, grid), exact_laplace_u),
        "laplace_v": (laplace_v(v, grid), exact_laplace_v),
        "convective_u": (convective_u(u, v, grid), exact_convective_u),
        "convective_v": (convective_v(u, v, grid), exact_convective_v),
    }
    return grid, {name: rms_error(*values) for name, values in results.items()}


def test_second_order_convergence():
    """Print errors and observed orders for smooth fields under grid refinement."""
    print("\nSmooth-field grid-refinement checks")
    # Grid-refinement sequence
    resolutions = [(24, 24), (48, 48), (96, 96)]
    results = [smooth_errors(nx, ny) for nx, ny in resolutions]
    spacings = [max(grid.dx, grid.dy) for grid, errors in results]

    for name in results[0][1]:
        errors = [item[1][name] for item in results]
        # Observed convergence order
        orders = [
            np.log(errors[k] / errors[k + 1]) / np.log(spacings[k] / spacings[k + 1])
            for k in range(len(errors) - 1)
        ]
        passed = all(1.7 <= order <= 2.3 for order in orders)
        print(f"{'PASS' if passed else 'FAIL'}: {name} is approximately second-order")
        print(f"    resolutions: {resolutions}")
        print(f"    RMS errors:  {np.array2string(np.array(errors), precision=7)}")
        print(f"    orders:      {np.array2string(np.array(orders), precision=4)}")
        if not passed:
            failures.append(f"{name} convergence order")


def main():
    failures.clear()

    # Unit-square test grid
    grid = Grid2D(nx=6, ny=6, lx=1.0, ly=1.0)
    print(f"Operator test grid: nx={grid.nx}, ny={grid.ny}, dx={grid.dx}, dy={grid.dy}")
    check("test grid spacing dx = dy", grid.dx, grid.dy)
    test_shapes(grid)
    test_linear_fields(grid)
    test_quadratic_fields(grid)
    test_pressure(grid)
    test_second_order_convergence()

    print()
    if failures:
        print(f"{len(failures)} operator check(s) failed:")
        for name in failures:
            print(f"    {name}")
        raise AssertionError("Operator checks failed")

    print("All operator checks passed.")


if __name__ == "__main__":
    main()
