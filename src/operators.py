"""Staggered-grid finite-difference operators using NumPy [j, i] indexing."""


def divergence(u, v, grid):
    """Return divergence at all physical phi locations, shape (ny, nx)."""
    dx = grid.dx
    dy = grid.dy

    # Physical velocities, including wall-normal boundary values
    u_physical = u[grid.u_physical]
    v_physical = v[grid.v_physical]

    du = u_physical[:, 1:] - u_physical[:, :-1]
    dv = v_physical[1:, :] - v_physical[:-1, :]

    return du / dx + dv / dy


def gradient_x(phi, grid):
    """Return x-gradients at all padded u locations, shape (ny + 2, nx + 1)."""
    dx = grid.dx

    # Padded x-face differences
    d_phi_x = phi[:, 1:] - phi[:, :-1]

    return d_phi_x / dx


def gradient_y(phi, grid):
    """Return y-gradients at all padded v locations, shape (ny + 1, nx + 2)."""
    dy = grid.dy

    # Padded y-face differences
    d_phi_y = phi[1:, :] - phi[:-1, :]

    return d_phi_y / dy


def laplace_phi(phi, grid):
    """Return the Laplacian at all physical pressure cells, shape (ny, nx)."""
    dx = grid.dx
    dy = grid.dy

    # Pressure-cell targets; ghost values provide boundary neighbors
    d2_phi_xx = phi[1:-1, 2:] - 2 * phi[1:-1, 1:-1] + phi[1:-1, :-2]
    d2_phi_yy = phi[2:, 1:-1] - 2 * phi[1:-1, 1:-1] + phi[:-2, 1:-1]

    return d2_phi_xx / dx**2 + d2_phi_yy / dy**2


def pressure_from_phi(phi, grid, dt, Re):
    """Return zero-mean pressure at physical cell centers, Eq. (17.196)."""
    pressure = phi[grid.phi_physical] - dt / (2 * Re) * laplace_phi(phi, grid)

    return pressure - pressure.mean()


def laplace_u(u, grid):
    """Return the Laplacian at interior u momentum points, shape (ny, nx - 1)."""
    dx = grid.dx
    dy = grid.dy

    # Interior u momentum points; ghost rows provide near-wall neighbors
    d2_u_xx = u[1:-1, 2:] - 2 * u[1:-1, 1:-1] + u[1:-1, :-2]
    d2_u_yy = u[2:, 1:-1] - 2 * u[1:-1, 1:-1] + u[:-2, 1:-1]

    return d2_u_xx / dx**2 + d2_u_yy / dy**2


def laplace_v(v, grid):
    """Return the Laplacian at interior v momentum points, shape (ny - 1, nx)."""
    dx = grid.dx
    dy = grid.dy

    # Interior v momentum points; ghost columns provide near-wall neighbors
    d2_v_xx = v[1:-1, 2:] - 2 * v[1:-1, 1:-1] + v[1:-1, :-2]
    d2_v_yy = v[2:, 1:-1] - 2 * v[1:-1, 1:-1] + v[:-2, 1:-1]

    return d2_v_xx / dx**2 + d2_v_yy / dy**2


def hat_velocities(u, v, grid):
    """Average u and v to all phi locations; each result has shape (ny, nx)."""
    u_physical = u[grid.u_physical]
    v_physical = v[grid.v_physical]

    # Face-to-center velocity averages
    u_hat = (u_physical[:, 1:] + u_physical[:, :-1]) / 2
    v_hat = (v_physical[1:, :] + v_physical[:-1, :]) / 2

    return u_hat, v_hat


def convective_u(u, v, grid):
    """Return N_u at interior u momentum points, shape (ny, nx - 1)."""
    dx = grid.dx
    dy = grid.dy

    # Interior u momentum points, including near-wall rows
    v_hat = hat_velocities(u, v, grid)[1]

    # Centered derivatives at u locations
    du_dx = (u[1:-1, 2:] - u[1:-1, :-2]) / (2 * dx)
    du_dy = (u[2:, 1:-1] - u[:-2, 1:-1]) / (2 * dy)

    # Interpolate v to u locations
    v_at_u = (v_hat[:, :-1] + v_hat[:, 1:]) / 2

    adv_x = u[1:-1, 1:-1] * du_dx
    adv_y = v_at_u * du_dy

    return -(adv_x + adv_y)


def convective_v(u, v, grid):
    """Return N_v at interior v momentum points, shape (ny - 1, nx)."""
    dx = grid.dx
    dy = grid.dy

    # Interior v momentum points, including near-wall columns
    u_hat = hat_velocities(u, v, grid)[0]

    # Centered derivatives at v locations
    dv_dx = (v[1:-1, 2:] - v[1:-1, :-2]) / (2 * dx)
    dv_dy = (v[2:, 1:-1] - v[:-2, 1:-1]) / (2 * dy)

    # Interpolate u to v locations
    u_at_v = (u_hat[1:, :] + u_hat[:-1, :]) / 2

    adv_x = u_at_v * dv_dx
    adv_y = v[1:-1, 1:-1] * dv_dy

    return -(adv_x + adv_y)