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