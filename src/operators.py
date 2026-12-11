def divergence(u, v, grid):
    
    dx = grid.dx
    dy = grid.dy

    u_physical = u[grid.u_physical]
    v_physical = v[grid.v_physical]

    du = u_physical[:, 1:] - u_physical[:, :-1]
    dv = v_physical[1:, :] - v_physical[:-1, :]

    return du/dx + dv/dy
