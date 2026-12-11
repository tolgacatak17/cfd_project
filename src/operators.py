def divergence(u, v, grid):
    
    dx = grid.dx
    dy = grid.dy

    u_physical = u[grid.u_physical]
    v_physical = v[grid.v_physical]

    du = u_physical[:, 1:] - u_physical[:, :-1]
    dv = v_physical[1:, :] - v_physical[:-1, :]

    return du/dx + dv/dy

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