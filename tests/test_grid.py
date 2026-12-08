import numpy as np

from src.grid import Grid2D


failures = []


def check(name, actual, expected):
    """Compare values and print this check's result in the terminal."""
    passed = np.allclose(np.asarray(actual), np.asarray(expected))
    status = "PASS" if passed else "FAIL"
    print(f"{status}: {name}")
    print(f"    actual:   {actual}")
    print(f"    expected: {expected}")
    if not passed:
        failures.append(name)


def check_rejected(name, nx, ny, lx, ly):
    """Print whether Grid2D rejects invalid input."""
    try:
        Grid2D(nx=nx, ny=ny, lx=lx, ly=ly)
    except ValueError:
        print(f"PASS: {name} (invalid input rejected)")
    else:
        print(f"FAIL: {name} (invalid input was accepted)")
        failures.append(name)


def check_grid(label, grid):
    """Check the coordinates, ghost locations, shapes, and slices."""
    print(f"\n{label}")

    check("dx", grid.dx, grid.lx / grid.nx)
    check("dy", grid.dy, grid.ly / grid.ny)

    check("x_primary length", len(grid.x_primary), grid.nx + 1)
    check("y_primary length", len(grid.y_primary), grid.ny + 1)
    check("x_dual length", len(grid.x_dual), grid.nx)
    check("y_dual length", len(grid.y_dual), grid.ny)

    check(
        "x_dual midpoint coordinates",
        grid.x_dual,
        (grid.x_primary[:-1] + grid.x_primary[1:]) / 2,
    )
    check(
        "y_dual midpoint coordinates",
        grid.y_dual,
        (grid.y_primary[:-1] + grid.y_primary[1:]) / 2,
    )

    check(
        "x_dual_with_ghosts length",
        len(grid.x_dual_with_ghosts),
        grid.nx + 2,
    )
    check(
        "y_dual_with_ghosts length",
        len(grid.y_dual_with_ghosts),
        grid.ny + 2,
    )
    check(
        "x ghost endpoints",
        [grid.x_dual_with_ghosts[0], grid.x_dual_with_ghosts[-1]],
        [-grid.dx / 2, grid.lx + grid.dx / 2],
    )
    check(
        "y ghost endpoints",
        [grid.y_dual_with_ghosts[0], grid.y_dual_with_ghosts[-1]],
        [-grid.dy / 2, grid.ly + grid.dy / 2],
    )

    pressure = np.zeros(grid.pressure_padded_shape)
    u = np.zeros(grid.u_padded_shape)
    v = np.zeros(grid.v_padded_shape)

    check(
        "pressure padded shape",
        pressure.shape,
        (grid.ny + 2, grid.nx + 2),
    )
    check("u padded shape", u.shape, (grid.ny + 2, grid.nx + 1))
    check("v padded shape", v.shape, (grid.ny + 1, grid.nx + 2))

    check(
        "pressure physical shape",
        pressure[grid.pressure_physical].shape,
        grid.pressure_shape,
    )
    check(
        "u physical shape",
        u[grid.u_physical].shape,
        grid.u_shape,
    )
    check(
        "v physical shape",
        v[grid.v_physical].shape,
        grid.v_shape,
    )

    check(
        "pressure coordinate shape",
        (len(grid.y_dual_with_ghosts), len(grid.x_dual_with_ghosts)),
        pressure.shape,
    )
    check(
        "u coordinate shape",
        (len(grid.y_dual_with_ghosts), len(grid.x_primary)),
        u.shape,
    )
    check(
        "v coordinate shape",
        (len(grid.y_primary), len(grid.x_dual_with_ghosts)),
        v.shape,
    )


def main():
    # Check a square grid.
    square_grid = Grid2D(nx=5, ny=5, lx=1.0, ly=1.0)
    check_grid("Square grid (5 x 5)", square_grid)

    # Check a rectangular grid to catch x/y indexing mistakes.
    rectangular_grid = Grid2D(nx=3, ny=2, lx=6.0, ly=2.0)
    check_grid("Rectangular grid (3 x 2)", rectangular_grid)

    print("\nExact rectangular-grid coordinates")
    check("x_primary values", rectangular_grid.x_primary,
          [0.0, 2.0, 4.0, 6.0])
    check("y_primary values", rectangular_grid.y_primary,
          [0.0, 1.0, 2.0])
    check("x_dual values", rectangular_grid.x_dual,
          [1.0, 3.0, 5.0])
    check("y_dual values", rectangular_grid.y_dual,
          [0.5, 1.5])
    check(
        "x_dual_with_ghosts values",
        rectangular_grid.x_dual_with_ghosts,
        [-1.0, 1.0, 3.0, 5.0, 7.0],
    )
    check(
        "y_dual_with_ghosts values",
        rectangular_grid.y_dual_with_ghosts,
        [-0.5, 0.5, 1.5, 2.5],
    )

    print("\nInvalid-input checks")
    check_rejected("zero nx", 0, 5, 1.0, 1.0)
    check_rejected("zero ny", 5, 0, 1.0, 1.0)
    check_rejected("non-integer nx", 2.5, 5, 1.0, 1.0)
    check_rejected("zero lx", 5, 5, 0.0, 1.0)
    check_rejected("infinite ly", 5, 5, 1.0, np.inf)

    print()
    if failures:
        print(f"{len(failures)} check(s) failed: {', '.join(failures)}")
        raise AssertionError("Grid checks failed")

    print("All grid checks passed.")


if __name__ == "__main__":
    main()
