def divergence(u, v, grid):
    
    dx = grid.dx
    dy = grid.dy

    u_physical = u[grid.u_physical]
    v_physical = v[grid.v_physical]

    du = u_physical[:, 1:] - u_physical[:, :-1]
    dv = v_physical[1:, :] - v_physical[:-1, :]

    return du / dx + dv / dy


def gradient_x(phi, grid):

    dx = grid.dx
    phi_physical = phi[grid.phi_physical]
    d_phi_x = phi_physical[:, 1:] - phi_physical[:, :-1]

    return d_phi_x / dx


def gradient_y(phi, grid):

    dy = grid.dy
    phi_physical = phi[grid.phi_physical]
    d_phi_y = phi_physical[1:, :] - phi_physical[:-1, :]

    return d_phi_y / dy


def laplace_phi(phi, grid):

    dx = grid.dx
    dy = grid.dy

    phi_physical = phi[grid.phi_physical]

    d2_phi_xx = phi_physical[1:-1, 2:] - 2 * phi_physical[1:-1, 1:-1] + phi_physical[1:-1, :-2]
    d2_phi_yy = phi_physical[2:, 1:-1] - 2 * phi_physical[1:-1, 1:-1] + phi_physical[:-2, 1:-1]

    return d2_phi_xx / dx**2 + d2_phi_yy / dy**2


def laplace_u(u, grid):

    dx = grid.dx
    dy = grid.dy

    u_physical = u[grid.u_physical]

    d2_u_xx = u_physical[1:-1, 2:] - 2 * u_physical[1:-1, 1:-1] + u_physical[1:-1, :-2]
    d2_u_yy = u_physical[2:, 1:-1] - 2 * u_physical[1:-1, 1:-1] + u_physical[:-2, 1:-1]

    return d2_u_xx / dx**2 + d2_u_yy / dy**2


def laplace_v(v, grid):

    dx = grid.dx
    dy = grid.dy

    v_physical = v[grid.v_physical]

    d2_v_xx = v_physical[1:-1, 2:] - 2 * v_physical[1:-1, 1:-1] + v_physical[1:-1, :-2]
    d2_v_yy = v_physical[2:, 1:-1] - 2 * v_physical[1:-1, 1:-1] + v_physical[:-2, 1:-1]

    return d2_v_xx / dx**2 + d2_v_yy / dy**2


def hat_velocities(u, v, grid):
    
    u_physical = u[grid.u_physical]
    v_physical = v[grid.v_physical]

    u_hat = (u_physical[:, 1:] + u_physical[:, :-1]) / 2
    v_hat = (v_physical[1:, :] + v_physical[:-1, :]) / 2

    return u_hat, v_hat


def convective_u(u, v, grid):
    
    dx = grid.dx
    dy = grid.dy

    u_physical = u[grid.u_physical]
    v_hat = hat_velocities(u, v, grid)[1]

    du_dx = (u_physical[1:-1, 2:] - u_physical[1:-1, :-2]) / (2 * dx)
    du_dy = (u_physical[2:, 1:-1] - u_physical[:-2, 1:-1]) / (2 * dy)

    v_at_u = (v_hat[1:-1, :-1] + v_hat[1:-1, 1:]) / 2

    adv_x = u_physical[1:-1, 1:-1] * du_dx
    adv_y = v_at_u * du_dy

    return -(adv_x + adv_y)


def convective_v(u, v, grid):
    
    dx = grid.dx
    dy = grid.dy

    v_physical = v[grid.v_physical]
    u_hat = hat_velocities(u, v, grid)[0]

    dv_dx = (v_physical[1:-1, 2:] - v_physical[1:-1, :-2]) / (2 * dx)
    dv_dy = (v_physical[2:, 1:-1] - v_physical[:-2, 1:-1]) / (2 * dy)

    u_at_v = (u_hat[1:, 1:-1] + u_hat[:-1, 1:-1]) / 2

    adv_x = u_at_v * dv_dx
    adv_y = v_physical[1:-1, 1:-1] * dv_dy

    return -(adv_x + adv_y)