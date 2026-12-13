"""Boundary-condition updates for padded staggered-grid fields."""

from src.operators import gradient_x
from src.operators import gradient_y


# Velocity ghost rows for u and ghost columns for v.
def apply_velocity_ghost_bcs(u, v, grid, a=1, b=0, g_u_bottom=0, g_u_top=0, g_v_left=0, g_v_right=0):

    dx = grid.dx
    dy = grid.dy

    u[0, :] = (2 * dy * g_u_bottom - (a * dy - 2 * b) * u[1, :]) / (a * dy + 2 * b)
    u[-1, :] = (2 * dy * g_u_top - (a * dy - 2 * b) * u[-2, :]) / (a * dy + 2 * b)
    v[:, 0] = (2 * dx * g_v_left - (a * dx - 2 * b) * v[:, 1]) / (a * dx + 2 * b)
    v[:, -1] = (2 * dx * g_v_right - (a * dx - 2 * b) * v[:, -2]) / (a * dx + 2 * b)


# Predictor ghost values include the pressure-correction gradient.
def apply_predictor_ghost_bcs(u_star, v_star, phi_n, dt, grid, a=1, b=0, g_u_bottom=0, g_u_top=0, g_v_left=0, g_v_right=0):
    
    dx = grid.dx
    dy = grid.dy

    grad_phi_x = gradient_x(phi_n, grid)
    grad_phi_y = gradient_y(phi_n, grid)

    u_star[0, :] = (2 * dy * g_u_bottom + dt * ((a * dy + 2 * b) * grad_phi_x[0, :] + (a * dy - 2 * b) * grad_phi_x[1, :]) - (a * dy - 2 * b) * u_star[1, :]) / (a * dy + 2 * b)
    u_star[-1, :] = (2 * dy * g_u_top + dt * ((a * dy + 2 * b) * grad_phi_x[-1, :] + (a * dy - 2 * b) * grad_phi_x[-2, :]) - (a * dy - 2 * b) * u_star[-2, :]) / (a * dy + 2 * b)
    v_star[:, 0] = (2 * dx * g_v_left + dt * ((a * dx + 2 * b) * grad_phi_y[:, 0] + (a * dx - 2 * b) * grad_phi_y[:, 1]) - (a * dx - 2 * b) * v_star[:, 1]) / (a * dx + 2 * b)
    v_star[:, -1] = (2 * dx * g_v_right + dt * ((a * dx + 2 * b) * grad_phi_y[:, -1] + (a * dx - 2 * b) * grad_phi_y[:, -2]) - (a * dx - 2 * b) * v_star[:, -2]) / (a * dx + 2 * b)


# Physical velocity values located directly on the walls.
def apply_velocity_wall_bcs(u, v, grid, a=1, b=0, g_u_left=0, g_u_right=0, g_v_bottom=0, g_v_top=0):
    
    dx = grid.dx
    dy = grid.dy

    u[1:-1, 0] = (2 * dx * g_u_left + 4 * b * u[1:-1, 1] - b * u[1:-1, 2]) / (2 * a * dx + 3 * b)
    u[1:-1, -1] = (2 * dx * g_u_right + 4 * b * u[1:-1, -2] - b * u[1:-1, -3]) / (2 * a * dx + 3 * b)
    v[0, 1:-1] = (2 * dy * g_v_bottom + 4 * b * v[1, 1:-1] - b * v[2, 1:-1]) / (2 * a * dy + 3 * b)
    v[-1, 1:-1] = (2 * dy * g_v_top + 4 * b * v[-2, 1:-1] - b * v[-3, 1:-1]) / (2 * a * dy + 3 * b)


# Predictor values at wall-located velocity nodes.
def apply_predictor_wall_bcs(u_star, v_star, phi_n, dt, grid, a=1, b=0, g_u_left=0, g_u_right=0, g_v_bottom=0, g_v_top=0):
    
    dx = grid.dx
    dy = grid.dy

    grad_phi_x = gradient_x(phi_n, grid)
    grad_phi_y = gradient_y(phi_n, grid)

    u_star[1:-1, 0] = (2 * dx * g_u_left + dt * ((2 * dx * a + 3 * b) * grad_phi_x[1:-1, 0] 
                    - 4 * b * grad_phi_x[1:-1, 1] + b * grad_phi_x[1:-1, 2]) 
                    + 4 * b * u_star[1:-1, 1] - b * u_star[1:-1, 2]) / (2 * dx * a + 3 * b)
    
    u_star[1:-1, -1] = (2 * dx * g_u_right + dt * ((2 * dx * a + 3 * b) * grad_phi_x[1:-1, -1] 
                    - 4 * b * grad_phi_x[1:-1, -2] + b * grad_phi_x[1:-1, -3]) 
                    + 4 * b * u_star[1:-1, -2] - b * u_star[1:-1, -3]) / (2 * dx * a + 3 * b)
    
    v_star[0, 1:-1] = (2 * dy * g_v_bottom + dt * ((2 * dy * a + 3 * b) * grad_phi_y[0, 1:-1] 
                    - 4 * b * grad_phi_y[1, 1:-1] + b * grad_phi_y[2, 1:-1]) 
                    + 4 * b * v_star[1, 1:-1] - b * v_star[2, 1:-1]) / (2 * dy * a + 3 * b)
    
    v_star[-1, 1:-1] = (2 * dy * g_v_top + dt * ((2 * dy * a + 3 * b) * grad_phi_y[-1, 1:-1] 
                    - 4 * b * grad_phi_y[-2, 1:-1] + b * grad_phi_y[-3, 1:-1]) 
                    + 4 * b * v_star[-2, 1:-1] - b * v_star[-3, 1:-1]) / (2 * dy * a + 3 * b)

# Pressure-correction ghost values along the four edges.
def apply_phi_ghost_bcs(phi_np1, u_star, v_star, dt, grid, a=1, b=0, g_u_left=0, g_u_right=0, g_v_bottom=0, g_v_top=0):

    dx = grid.dx
    dy = grid.dy

    phi_np1[0, 1:-1] = ((dy / dt) * (-2 * dy * g_v_bottom + (2 * dy * a + 3 * b) * v_star[0, 1:-1] 
                    - 4 * b * v_star[1, 1:-1] + b * v_star[2, 1:-1]) - (2 * dy * a + 7 * b) * phi_np1[1, 1:-1] 
                    + 5 * b * phi_np1[2, 1:-1] - b * phi_np1[3, 1:-1]) / (-(2 * dy * a + 3 * b))

    phi_np1[-1, 1:-1] = ((dy / dt) * (-2 * dy * g_v_top + (2 * dy * a + 3 * b) * v_star[-1, 1:-1] 
                    - 4 * b * v_star[-2, 1:-1] + b * v_star[-3, 1:-1]) - (2 * dy * a + 7 * b) * phi_np1[-2, 1:-1] 
                    + 5 * b * phi_np1[-3, 1:-1] - b * phi_np1[-4, 1:-1]) / (-(2 * dy * a + 3 * b))

    phi_np1[1:-1, 0] = ((dx / dt) * (-2 * dx * g_u_left + (2 * dx * a + 3 * b) * u_star[1:-1, 0] 
                    - 4 * b * u_star[1:-1, 1] + b * u_star[1:-1, 2]) - (2 * dx * a + 7 * b) * phi_np1[1:-1, 1] 
                    + 5 * b * phi_np1[1:-1, 2] - b * phi_np1[1:-1, 3]) / (-(2 * dx * a + 3 * b))

    phi_np1[1:-1, -1] = ((dx / dt) * (-2 * dx * g_u_right + (2 * dx * a + 3 * b) * u_star[1:-1, -1] 
                    - 4 * b * u_star[1:-1, -2] + b * u_star[1:-1, -3]) - (2 * dx * a + 7 * b) * phi_np1[1:-1, -2] 
                    + 5 * b * phi_np1[1:-1, -3] - b * phi_np1[1:-1, -4]) / (-(2 * dx * a + 3 * b))
