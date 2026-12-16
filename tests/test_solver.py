"""Printed time-stepping checks for the lid-driven cavity solver."""

from hashlib import sha256
from pathlib import Path
from tempfile import gettempdir

import numpy as np
from scipy.fft import dst, idst, dctn, idctn

from src.grid import Grid2D
from src.operators import gradient_x, gradient_y, divergence
from src.operators import laplace_u, laplace_v, convective_u, convective_v, pressure_from_phi
from src.boundary_conditions import apply_velocity_ghost_bcs, apply_predictor_ghost_bcs
from src.linear_systems import factor_systems
from src.solver import advance_ab2, initialize_state, startup_heun


SINGLE_N = 32
PRODUCTION_MAX_N = 256
GRID_SIZES = (4, 8, 16, 32, 64, 128, 256, 512, 1024)
CFL_VALUES = (0.125, 0.25, 0.5, 0.8, 1.0, 1.25, 1.6, 2.0, 2.5)
CFL_FINAL_TIME = 10.0
GRID_FINAL_TIME = 0.125
TIME_INVERSE_STEPS = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
TIME_FINAL_TIME = 0.125


class StudyInstability(RuntimeError):
    """Report a nonfinite or divergent velocity in a CFL experiment."""


def projected_step(u, v, phi, Nu, Nv, grid, dt, Re):
    """Solve the unchanged CN predictor and projection with sine/cosine transforms."""
    N = grid.nx
    h = grid.dx
    alpha = dt / (2 * Re * h**2)
    gx, gy = gradient_x(phi, grid), gradient_y(phi, grid)
    us, vs = np.zeros_like(u), np.zeros_like(v)
    us[1:-1, 0], us[1:-1, -1] = dt * gx[1:-1, 0], dt * gx[1:-1, -1]
    vs[0, 1:-1], vs[-1, 1:-1] = dt * gy[0, 1:-1], dt * gy[-1, 1:-1]
    ru = u[1:-1, 1:-1] + dt * Nu + dt / (2 * Re) * laplace_u(u, grid)
    rv = v[1:-1, 1:-1] + dt * Nv + dt / (2 * Re) * laplace_v(v, grid)
    ru[:, 0] += alpha * us[1:-1, 0]
    ru[:, -1] += alpha * us[1:-1, -1]
    rv[0, :] += alpha * vs[0, 1:-1]
    rv[-1, :] += alpha * vs[-1, 1:-1]
    ru[0] += alpha * dt * (gx[0, 1:-1] + gx[1, 1:-1])
    ru[-1] += alpha * (2 + dt * (gx[-1, 1:-1] + gx[-2, 1:-1]))
    rv[:, 0] += alpha * dt * (gy[1:-1, 0] + gy[1:-1, 1])
    rv[:, -1] += alpha * dt * (gy[1:-1, -1] + gy[1:-1, -2])

    # Nodal and cell-centered Dirichlet Laplacian eigenvalues
    nodal = 4 * np.sin(np.pi * np.arange(1, N) / (2 * N))**2
    centered = 4 * np.sin(np.pi * np.arange(1, N + 1) / (2 * N))**2
    ru = dst(dst(ru, type=1, axis=1, norm="ortho"), type=2, axis=0, norm="ortho")
    rv = dst(dst(rv, type=2, axis=1, norm="ortho"), type=1, axis=0, norm="ortho")
    ru /= 1 + alpha * (centered[:, None] + nodal[None, :])
    rv /= 1 + alpha * (nodal[:, None] + centered[None, :])
    us[1:-1, 1:-1] = idst(idst(ru, type=2, axis=0, norm="ortho"), type=1, axis=1, norm="ortho")
    vs[1:-1, 1:-1] = idst(idst(rv, type=1, axis=0, norm="ortho"), type=2, axis=1, norm="ortho")
    apply_predictor_ghost_bcs(us, vs, phi, dt, grid, g_u_top=1)

    # Eliminate pressure ghosts with the prescribed normal velocity
    rhs = divergence(us, vs, grid) / dt
    rhs[:, 0] += us[1:-1, 0] / (dt * h)
    rhs[:, -1] -= us[1:-1, -1] / (dt * h)
    rhs[0] += vs[0, 1:-1] / (dt * h)
    rhs[-1] -= vs[-1, 1:-1] / (dt * h)
    eigen = -4 * np.sin(np.pi * np.arange(N) / (2 * N))**2 / h**2
    denom = eigen[:, None] + eigen[None, :]
    denom[0, 0] = 1

    # Neumann Poisson solve and the physical-cell pressure reference
    coefficients = dctn(rhs, type=2, norm="ortho") / denom
    coefficients[0, 0] = 0
    pn = np.zeros_like(phi)
    pn[1:-1, 1:-1] = idctn(coefficients, type=2, norm="ortho")
    pn[1:-1, 1:-1] -= pn[1, 1]
    pn[1:-1, 0] = pn[1:-1, 1] - h / dt * us[1:-1, 0]
    pn[1:-1, -1] = pn[1:-1, -2] + h / dt * us[1:-1, -1]
    pn[0, 1:-1] = pn[1, 1:-1] - h / dt * vs[0, 1:-1]
    pn[-1, 1:-1] = pn[-2, 1:-1] + h / dt * vs[-1, 1:-1]

    # Projection and tangential velocity ghost restoration
    un, vn = us - dt * gradient_x(pn, grid), vs - dt * gradient_y(pn, grid)
    apply_velocity_ghost_bcs(un, vn, grid, g_u_top=1)
    return un, vn, pn


def fast_start(u, v, phi, grid, dt, Re):
    """Use the same two projected Heun stages as the production solver."""
    nu, nv = convective_u(u, v, grid), convective_v(u, v, grid)
    ue, ve, _ = projected_step(u, v, phi, nu, nv, grid, dt, Re)
    nue, nve = convective_u(ue, ve, grid), convective_v(ue, ve, grid)
    un, vn, pn = projected_step(u, v, phi, (nu + nue)/2, (nv + nve)/2, grid, dt, Re)
    return un, vn, pn, convective_u(un, vn, grid), convective_v(un, vn, grid), nu, nv


def fast_advance(u, v, phi, nu, nv, old_u, old_v, grid, dt, Re):
    """Use the production AB2 combination with separable linear solves."""
    un, vn, pn = projected_step(u, v, phi, (3 * nu - old_u)/2, (3 * nv - old_v)/2, grid, dt, Re)
    return un, vn, pn, convective_u(un, vn, grid), convective_v(un, vn, grid)


def study_case(grid, dt, Re, steps):
    """Run one cavity case and cache the completed result."""
    # The cache name follows the source files, so edited code never reuses old results
    sources = [*sorted((Path(__file__).resolve().parents[1] / "src").glob("*.py")), Path(__file__)]
    version = sha256(b"".join(path.read_bytes() for path in sources if path.name != "run_cavity.py")).hexdigest()[:12]
    cache = Path(gettempdir()) / f"cfd_solver_studies_{version}"
    cache.mkdir(exist_ok=True)
    path = cache / f"N{grid.nx}_dt{dt:.16g}_Re{Re:g}_steps{steps}.npz"
    if path.exists():
        with np.load(path) as data:
            return tuple(data[key] for key in ("u", "v", "phi", "times", "divergence", "du", "dv"))
    print(f"Running N={grid.nx}, dt={dt:.8g}, CFL={dt/grid.dx:g}, steps={steps}", flush=True)

    # The src solver runs every case except the largest grids, which use the equivalent transforms
    start, advance = fast_start, fast_advance
    if grid.nx <= PRODUCTION_MAX_N:
        factors = factor_systems(grid, dt, Re)
        start, advance = startup_heun, lambda *state: advance_ab2(*state, factors)

    u0, v0, p0 = initialize_state(grid)
    u, v, phi, nu, nv, old_u, old_v = start(u0, v0, p0, grid, dt, Re)
    ds = [np.max(np.abs(divergence(u, v, grid)))]
    dus = [np.max(np.abs(u[grid.u_physical] - u0[grid.u_physical]))]
    dvs = [np.max(np.abs(v[grid.v_physical] - v0[grid.v_physical]))]
    for step in range(2, steps + 1):
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                un, vn, pn, nun, nvn = advance(u, v, phi, nu, nv, old_u, old_v, grid, dt, Re)
        except FloatingPointError as error:
            raise StudyInstability(f"CFL={dt/grid.dx:g}: numerical breakdown at t={step*dt:g}") from error
        if not np.all(np.isfinite(un)) or not np.all(np.isfinite(vn)) or max(np.max(abs(un)), np.max(abs(vn))) > 1.e6:
            raise StudyInstability(f"CFL={dt/grid.dx:g}: divergent velocity at t={step*dt:g}")
        ds.append(np.max(np.abs(divergence(un, vn, grid))))
        dus.append(np.max(np.abs(un[grid.u_physical] - u[grid.u_physical])))
        dvs.append(np.max(np.abs(vn[grid.v_physical] - v[grid.v_physical])))
        u, v, phi, old_u, old_v, nu, nv = un, vn, pn, nu, nv, nun, nvn
        if step % 64 == 0:
            print(f"  N={grid.nx}: {step}/{steps} steps", flush=True)
    times = dt * np.arange(1, steps + 1)
    np.savez_compressed(path, u=u, v=v, phi=phi, times=times, divergence=ds, du=dus, dv=dvs)
    return u, v, phi, times, np.asarray(ds), np.asarray(dus), np.asarray(dvs)


def adjacent_grid_rms(coarse, fine):
    """Return RMS differences between (u, v, pressure) on one grid and the next finer grid."""
    (cu, cv, cp), (fu, fv, fp) = coarse, fine
    N = cp.shape[0]
    faces, centers = np.arange(N + 1) / N, (np.arange(N) + 0.5) / N

    # Fine values are averaged onto the coarse faces and cell centers
    differences = {
        "u": (cu - (fu[0::2, ::2] + fu[1::2, ::2]) / 2, faces, centers),
        "v": (cv - (fv[::2, 0::2] + fv[::2, 1::2]) / 2, centers, faces),
        "pi": (cp - (fp[0::2, 0::2] + fp[1::2, 0::2] + fp[0::2, 1::2] + fp[1::2, 1::2]) / 4, centers, centers),
    }

    # The lid corners are singular, so each field is also measured without a small box there
    box = 1 / 32
    rms = {}
    for name, (difference, x, y) in differences.items():
        x, y = np.meshgrid(x, y)
        kept = difference[~((y > 1 - box) & ((x < box) | (x > 1 - box)))]
        if name == "pi":
            kept = kept - kept.mean()
        rms[name] = np.sqrt(np.mean(kept**2))
        rms[f"{name} whole"] = np.sqrt(np.mean(difference**2))
    return rms


failures = []


def check_close(name, actual, expected, tolerance=1.0e-10):
    """Print the maximum difference and record failed comparisons."""
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    if expected.shape and actual.shape != expected.shape:
        print(f"FAIL: {name}; shape {actual.shape} != {expected.shape}")
        failures.append(name)
        return

    difference = np.abs(actual - expected)
    maximum = float(np.max(difference)) if difference.size else 0.0
    passed = np.all(np.isfinite(actual)) and maximum <= tolerance
    print(f"{'PASS' if passed else 'FAIL'}: {name}; max difference = {maximum:.3e}")
    if not passed:
        failures.append(name)


def check_positive(name, value):
    """Print a positive quantity and record failed checks."""
    passed = np.isfinite(value) and value > 0.0
    print(f"{'PASS' if passed else 'FAIL'}: {name}; value = {value:.3e}")
    if not passed:
        failures.append(name)


def check_range(name, value, lower, upper):
    """Print a measured value and check its expected interval."""
    passed = np.isfinite(value) and lower <= value <= upper
    print(f"{'PASS' if passed else 'FAIL'}: {name}; value = {value:.6e}, expected [{lower:g}, {upper:g}]")
    if not passed:
        failures.append(name)


def check_state(label, u, v, phi, grid):
    """Check field layout, continuity, gauge, and cavity wall values."""
    print(f"\n{label}")

    # Padded field shapes and pressure reference
    check_close("u shape", u.shape, grid.u_padded_shape)
    check_close("v shape", v.shape, grid.v_padded_shape)
    check_close("phi shape", phi.shape, grid.phi_padded_shape)
    check_close("pressure reference", phi[1, 1], 0.0)

    # Continuity at every physical cell center
    div = divergence(u, v, grid)
    check_close("cell-center divergence", div, np.zeros(grid.phi_shape))

    # Tangential wall values use the average of adjacent and ghost nodes
    check_close("bottom u wall", (u[0, :] + u[1, :]) / 2, 0.0)
    check_close("top u lid", (u[-1, :] + u[-2, :]) / 2, 1.0)
    check_close("left v wall", (v[:, 0] + v[:, 1]) / 2, 0.0)
    check_close("right v wall", (v[:, -1] + v[:, -2]) / 2, 0.0)

    # Normal velocity is stored directly on each wall
    check_close("left u wall", u[1:-1, 0], 0.0)
    check_close("right u wall", u[1:-1, -1], 0.0)
    check_close("bottom v wall", v[0, 1:-1], 0.0)
    check_close("top v wall", v[-1, 1:-1], 0.0)

    print(f"max |u physical| = {np.max(np.abs(u[grid.u_physical])):.3e}; "
          f"max |v physical| = {np.max(np.abs(v[grid.v_physical])):.3e}; "
          f"max |divergence| = {np.max(np.abs(div)):.3e}")


def test_time_steps(grid, dt, Re):
    """Check initialization, Heun startup, and two AB2 steps."""
    print(f"\nSolver test grid: N={grid.nx}, dx=dy={grid.dx:.5f}, dt={dt:.5f}, Re={Re:g}")

    # Rest state with an imposed moving lid
    u_0, v_0, phi_0 = initialize_state(grid)
    check_state("Initial state", u_0, v_0, phi_0, grid)
    check_close("initial physical u", u_0[grid.u_physical], 0.0)
    check_close("initial physical v", v_0[grid.v_physical], 0.0)
    u_0_copy, v_0_copy, phi_0_copy = u_0.copy(), v_0.copy(), phi_0.copy()

    # Second-order one-step startup and its convection history
    u_1, v_1, phi_1, N_u_1, N_v_1, N_u_0, N_v_0 = startup_heun(u_0, v_0, phi_0, grid, dt, Re)
    check_state("Heun startup, n=1", u_1, v_1, phi_1, grid)
    check_close("startup leaves initial u unchanged", u_0, u_0_copy)
    check_close("startup leaves initial v unchanged", v_0, v_0_copy)
    check_close("startup leaves initial phi unchanged", phi_0, phi_0_copy)
    check_close("N_u at n=0", N_u_0, convective_u(u_0, v_0, grid))
    check_close("N_v at n=0", N_v_0, convective_v(u_0, v_0, grid))
    check_close("N_u at n=1", N_u_1, convective_u(u_1, v_1, grid))
    check_close("N_v at n=1", N_v_1, convective_v(u_1, v_1, grid))
    check_positive("startup interior flow", np.max(np.abs(u_1[1:-1, 1:-1])))

    # Multistep advance with the previous convection values
    u_1_copy, v_1_copy, phi_1_copy = u_1.copy(), v_1.copy(), phi_1.copy()
    u_2, v_2, phi_2, N_u_2, N_v_2 = advance_ab2(
        u_1, v_1, phi_1, N_u_1, N_v_1, N_u_0, N_v_0, grid, dt, Re)
    check_state("AB2 step, n=2", u_2, v_2, phi_2, grid)
    check_close("AB2 leaves input u unchanged", u_1, u_1_copy)
    check_close("AB2 leaves input v unchanged", v_1, v_1_copy)
    check_close("AB2 leaves input phi unchanged", phi_1, phi_1_copy)
    check_close("N_u at n=2", N_u_2, convective_u(u_2, v_2, grid))
    check_close("N_v at n=2", N_v_2, convective_v(u_2, v_2, grid))
    check_positive("first AB2 velocity change", np.max(np.abs(u_2 - u_1)))

    # History shift for the following AB2 step
    u_3, v_3, phi_3, N_u_3, N_v_3 = advance_ab2(
        u_2, v_2, phi_2, N_u_2, N_v_2, N_u_1, N_v_1, grid, dt, Re)
    check_state("AB2 step, n=3", u_3, v_3, phi_3, grid)
    check_close("N_u at n=3", N_u_3, convective_u(u_3, v_3, grid))
    check_close("N_v at n=3", N_v_3, convective_v(u_3, v_3, grid))
    check_positive("second AB2 velocity change", np.max(np.abs(u_3 - u_2)))


def integrate_to_time(grid, dt, Re, steps):
    """Advance a fixed interval for a temporal refinement check."""
    u_0, v_0, phi_0 = initialize_state(grid)
    u_n, v_n, phi_n, N_u_n, N_v_n, N_u_previous, N_v_previous = startup_heun(
        u_0, v_0, phi_0, grid, dt, Re)
    for _ in range(2, steps + 1):
        u_np1, v_np1, phi_np1, N_u_np1, N_v_np1 = advance_ab2(
            u_n, v_n, phi_n, N_u_n, N_v_n, N_u_previous, N_v_previous,
            grid, dt, Re)
        u_n, v_n, phi_n = u_np1, v_np1, phi_np1
        N_u_previous, N_v_previous = N_u_n, N_v_n
        N_u_n, N_v_n = N_u_np1, N_v_np1
    return u_n[grid.u_physical], v_n[grid.v_physical], phi_n[grid.phi_physical]


def test_time_refinement(grid, Re):
    """Check the expected second-order error reduction at fixed final time."""
    print("\nTemporal refinement: N=32, Re=100, final time=0.125")

    # Nine step sizes share one spatial grid and the same final time
    fields = [integrate_to_time(grid, 1 / inverse_dt, Re, round(TIME_FINAL_TIME * inverse_dt))
              for inverse_dt in TIME_INVERSE_STEPS]

    # Velocity differences should approach a factor of four; correction differences approach two
    for component, name, lower, upper in ((0, "u", 3.8, 4.2),
                                         (1, "v", 3.8, 4.2),
                                         (2, "phi correction", 1.8, 2.2)):
        differences = [np.sqrt(np.mean((fields[k][component] - fields[k + 1][component])**2))
                       for k in range(len(fields) - 1)]
        ratios = np.asarray(differences[:-1]) / np.asarray(differences[1:])
        print(f"{name}: successive RMS differences = "
              f"{', '.join(f'{value:.3e}' for value in differences)}")
        print(f"{name}: refinement ratios = "
              f"{', '.join(f'{value:.3f}' for value in ratios)}")
        # Only the finest levels are used for the asymptotic-order assertion
        for index, ratio in enumerate(ratios[-3:], start=len(ratios)-2):
            check_range(f"{name} refinement ratio {index}", ratio, lower, upper)


def run_to_final_time(grid, Re, cfl, final_time):
    """Advance a case with dt set by the specified lid-based CFL number."""
    dt = cfl * grid.dx
    steps = round(final_time / dt)
    if not np.isclose(steps * dt, final_time):
        raise ValueError("Final time must be an exact multiple of dt")
    u, v, phi, _, _, _, _ = study_case(grid, dt, Re, steps)
    return u, v, phi


def test_grid_and_cfl_refinement(Re):
    """Print fixed-CFL grid checks and fixed-grid CFL sensitivity checks."""
    print("\nGrid refinement at fixed CFL=0.25, final time=0.125")
    grid_fields = []
    grid_sizes = GRID_SIZES
    for N in grid_sizes:
        grid = Grid2D(nx=N, ny=N, lx=1.0, ly=1.0)
        u, v, phi = run_to_final_time(grid, Re, cfl=0.25, final_time=0.125)
        div_max = np.max(np.abs(divergence(u, v, grid)))
        print(f"N={N}: dt={0.25 * grid.dx:.5f}; max |divergence|={div_max:.3e}; "
              f"max |u|={np.max(np.abs(u[grid.u_physical])):.3e}; "
              f"max |v|={np.max(np.abs(v[grid.v_physical])):.3e}")
        check_close(f"N={N} fixed-CFL divergence", divergence(u, v, grid),
                    np.zeros(grid.phi_shape), tolerance=1.0e-10)
        grid_fields.append((u[grid.u_physical], v[grid.v_physical],
                            pressure_from_phi(phi, grid, 0.25 * grid.dx, Re)))

    # Away from the singular lid corners, velocity should be second order on the finest grids
    rms = [adjacent_grid_rms(*pair) for pair in zip(grid_fields[:-1], grid_fields[1:])]
    for name in rms[0]:
        values = np.array([entry[name] for entry in rms])
        orders = np.log2(values[:-1] / values[1:])
        print(f"{name}: RMS differences = {', '.join(f'{value:.3e}' for value in values)}")
        print(f"{name}: observed orders = {', '.join(f'{order:.2f}' for order in orders)}")
        if name in ("u", "v"):
            for N, order in zip(grid_sizes[-2:], orders[-2:]):
                check_range(f"N={N} {name} spatial order away from corners", order, 1.9, 2.15)

    print("\nCFL sensitivity at fixed N=32, final time=10")
    cfl_fields = []
    cfl_values = CFL_VALUES
    for cfl in cfl_values:
        grid = Grid2D(nx=SINGLE_N, ny=SINGLE_N, lx=1.0, ly=1.0)
        try:
            u, v, phi = run_to_final_time(grid, Re, cfl, final_time=CFL_FINAL_TIME)
        except StudyInstability as error:
            print(f"DETECTED: {error}")
            cfl_fields.append(None)
            continue
        div_max = np.max(np.abs(divergence(u, v, grid)))
        print(f"CFL={cfl:g}: dt={cfl * grid.dx:.5f}; max |divergence|={div_max:.3e}; "
              f"max |u|={np.max(np.abs(u[grid.u_physical])):.3e}; "
              f"max |v|={np.max(np.abs(v[grid.v_physical])):.3e}")
        check_close(f"CFL={cfl:g} divergence", divergence(u, v, grid),
                    np.zeros(grid.phi_shape), tolerance=1.0e-10)
        cfl_fields.append((u[grid.u_physical], v[grid.v_physical]))

    # Compare each CFL result with the smallest-CFL reference
    for index, cfl in enumerate(cfl_values[1:], start=1):
        if cfl_fields[index] is None:
            print(f"CFL={cfl:g}: unstable; final-time RMS difference is undefined")
            continue
        differences = [np.sqrt(np.mean((cfl_fields[index][component]
                                        - cfl_fields[0][component])**2))
                       for component in (0, 1)]
        print(f"CFL={cfl:g} relative to CFL=0.125: RMS differences "
              f"u={differences[0]:.3e}, v={differences[1]:.3e}")
        if cfl <= 1.6:
            check_range(f"CFL={cfl:g} u sensitivity", differences[0], 0, 1.e-5)
            check_range(f"CFL={cfl:g} v sensitivity", differences[1], 0, 1.e-5)
        else:
            print(f"CFL={cfl:g}: large-CFL result is reported as a stability experiment")


def test_stored_factors(Re):
    """Check that stored matrix factors reproduce the direct sparse solves."""
    print("\nStored matrix factors versus direct solves")
    grid = Grid2D(nx=SINGLE_N, ny=SINGLE_N, lx=1.0, ly=1.0)
    dt = 0.25 * grid.dx
    factors = factor_systems(grid, dt, Re)
    start = startup_heun(*initialize_state(grid), grid, dt, Re)
    direct = advance_ab2(*start, grid, dt, Re)
    stored = advance_ab2(*start, grid, dt, Re, factors)
    for name, actual, expected in zip(("u", "v", "phi"), stored, direct):
        check_close(f"stored-factor {name}", actual, expected)


def test_transform_equivalence():
    """Compare transform solves with production sparse solves before large runs."""
    for N in (8, 16, 32):
        grid = Grid2D(N, N, 1.0, 1.0)
        dt = 0.25 / N
        sparse = startup_heun(*initialize_state(grid), grid, dt, 100.0)
        fast = fast_start(*initialize_state(grid), grid, dt, 100.0)
        for step in range(4):
            for name, actual, expected in zip(("u", "v", "phi", "N_u", "N_v"), fast[:5], sparse[:5]):
                check_close(f"N={N}, step={step+1}: transform {name}", actual, expected)
            if step < 3:
                new_sparse = advance_ab2(*sparse, grid, dt, 100.0)
                new_fast = fast_advance(*fast, grid, dt, 100.0)
                sparse = (*new_sparse, sparse[3], sparse[4])
                fast = (*new_fast, fast[3], fast[4])


def main():
    """Run integration, refinement, and CFL checks."""
    failures.clear()

    # One fixed resolution is shared by the integration and CFL checks
    grid = Grid2D(nx=SINGLE_N, ny=SINGLE_N, lx=1.0, ly=1.0)
    test_time_steps(grid, dt=0.04 * grid.dx, Re=100.0)
    test_time_refinement(Grid2D(nx=SINGLE_N, ny=SINGLE_N, lx=1.0, ly=1.0), Re=100.0)
    test_stored_factors(Re=100.0)
    test_transform_equivalence()
    test_grid_and_cfl_refinement(Re=100.0)

    # Summary
    print()
    if failures:
        print(f"{len(failures)} solver check(s) failed:")
        for name in failures:
            print(f"    {name}")
        raise AssertionError("Solver checks failed")
    print("All solver checks passed.")


if __name__ == "__main__":
    main()
