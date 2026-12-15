import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

from src.operators import divergence


def assemble_predictor_u(u_n, N_u_n, N_u_previous, L_u_n, grad_phi_x_n,
                         grid, dt, Re, g_u_bottom, g_u_top,
                         g_u_left, g_u_right, a=1, b=0):
    ny, nx = grid.ny, grid.nx
    dx, dy = grid.dx, grid.dy

    nrows, ncols = grid.u_padded_shape
    n_unknowns = nrows * ncols

    A = lil_matrix((n_unknowns, n_unknowns), dtype=float)
    rhs_u = np.zeros(n_unknowns)

    def index(j_padded, i_padded):
        return j_padded * ncols + i_padded

    alpha_x = dt / (2 * Re * dx**2)
    alpha_y = dt / (2 * Re * dy**2)

    for j_local in range(ny):
        j_padded = j_local + 1

        for i_local in range(nx - 1):
            i_padded = i_local + 1
            row = index(j_padded, i_padded)

            A[row, index(j_padded, i_padded)] = 1 + 2 * alpha_x + 2 * alpha_y
            A[row, index(j_padded, i_padded - 1)] = -alpha_x
            A[row, index(j_padded, i_padded + 1)] = -alpha_x
            A[row, index(j_padded - 1, i_padded)] = -alpha_y
            A[row, index(j_padded + 1, i_padded)] = -alpha_y

            rhs_u[row] = (u_n[j_padded, i_padded]
                          + (dt / 2) * (3 * N_u_n[j_local, i_local] - N_u_previous[j_local, i_local])
                          + (dt / (2 * Re)) * L_u_n[j_local, i_local])

    g_u_bottom = np.broadcast_to(g_u_bottom, (nx + 1,))
    g_u_top = np.broadcast_to(g_u_top, (nx + 1,))

    for i_padded in range(nx + 1):
        bottom_row = index(0, i_padded)

        A[bottom_row, index(0, i_padded)] = a * dy + 2 * b
        A[bottom_row, index(1, i_padded)] = a * dy - 2 * b
        rhs_u[bottom_row] = (2 * dy * g_u_bottom[i_padded]
                             + dt * ((a * dy + 2 * b) * grad_phi_x_n[0, i_padded] 
                             + (a * dy - 2 * b) * grad_phi_x_n[1, i_padded]))

        top_row = index(ny + 1, i_padded)

        A[top_row, index(ny + 1, i_padded)] = a * dy + 2 * b
        A[top_row, index(ny, i_padded)] = a * dy - 2 * b
        rhs_u[top_row] = (2 * dy * g_u_top[i_padded]
                          + dt * ((a * dy + 2 * b) * grad_phi_x_n[ny + 1, i_padded] 
                          + (a * dy - 2 * b) * grad_phi_x_n[ny, i_padded]))

    g_u_left = np.broadcast_to(g_u_left, (ny,))
    g_u_right = np.broadcast_to(g_u_right, (ny,))

    for j_local in range(ny):
        j_padded = j_local + 1

        left_row = index(j_padded, 0)

        A[left_row, index(j_padded, 0)] = 2 * dx * a + 3 * b
        A[left_row, index(j_padded, 1)] = -4 * b
        A[left_row, index(j_padded, 2)] = b
        rhs_u[left_row] = (2 * dx * g_u_left[j_local]
                           + dt * ((2 * dx * a + 3 * b) * grad_phi_x_n[j_padded, 0] 
                           - 4 * b * grad_phi_x_n[j_padded, 1] + b * grad_phi_x_n[j_padded, 2]))

        right_row = index(j_padded, nx)

        A[right_row, index(j_padded, nx)] = 2 * dx * a + 3 * b
        A[right_row, index(j_padded, nx - 1)] = -4 * b
        A[right_row, index(j_padded, nx - 2)] = b
        rhs_u[right_row] = (2 * dx * g_u_right[j_local]
                            + dt * ((2 * dx * a + 3 * b) * grad_phi_x_n[j_padded, nx] 
                            - 4 * b * grad_phi_x_n[j_padded, nx - 1] + b * grad_phi_x_n[j_padded, nx - 2]))

    return A.tocsr(), rhs_u


def solve_predictor_u(A_u, rhs_u, grid):
    u_star_flat = spsolve(A_u, rhs_u)
    return u_star_flat.reshape(grid.u_padded_shape)


def assemble_predictor_v(v_n, N_v_n, N_v_previous, L_v_n, grad_phi_y_n,
                         grid, dt, Re, g_v_left, g_v_right,
                         g_v_bottom, g_v_top, a=1, b=0):
    ny, nx = grid.ny, grid.nx
    dx, dy = grid.dx, grid.dy

    nrows, ncols = grid.v_padded_shape
    n_unknowns = nrows * ncols

    A = lil_matrix((n_unknowns, n_unknowns), dtype=float)
    rhs_v = np.zeros(n_unknowns)

    def index(j_padded, i_padded):
        return j_padded * ncols + i_padded

    alpha_x = dt / (2 * Re * dx**2)
    alpha_y = dt / (2 * Re * dy**2)

    for j_local in range(ny - 1):
        j_padded = j_local + 1

        for i_local in range(nx):
            i_padded = i_local + 1
            row = index(j_padded, i_padded)

            A[row, index(j_padded, i_padded)] = 1 + 2 * alpha_x + 2 * alpha_y
            A[row, index(j_padded, i_padded - 1)] = -alpha_x
            A[row, index(j_padded, i_padded + 1)] = -alpha_x
            A[row, index(j_padded - 1, i_padded)] = -alpha_y
            A[row, index(j_padded + 1, i_padded)] = -alpha_y

            rhs_v[row] = (v_n[j_padded, i_padded]
                          + (dt / 2) * (3 * N_v_n[j_local, i_local] - N_v_previous[j_local, i_local])
                          + (dt / (2 * Re)) * L_v_n[j_local, i_local])

    g_v_left = np.broadcast_to(g_v_left, (ny + 1,))
    g_v_right = np.broadcast_to(g_v_right, (ny + 1,))

    for j_padded in range(ny + 1):
        left_row = index(j_padded, 0)

        A[left_row, index(j_padded, 0)] = a * dx + 2 * b
        A[left_row, index(j_padded, 1)] = a * dx - 2 * b
        rhs_v[left_row] = (2 * dx * g_v_left[j_padded]
                           + dt * ((a * dx + 2 * b) * grad_phi_y_n[j_padded, 0] 
                           + (a * dx - 2 * b) * grad_phi_y_n[j_padded, 1]))

        right_row = index(j_padded, nx + 1)

        A[right_row, index(j_padded, nx + 1)] = a * dx + 2 * b
        A[right_row, index(j_padded, nx)] = a * dx - 2 * b
        rhs_v[right_row] = (2 * dx * g_v_right[j_padded]
                            + dt * ((a * dx + 2 * b) * grad_phi_y_n[j_padded, nx + 1] 
                            + (a * dx - 2 * b) * grad_phi_y_n[j_padded, nx]))

    g_v_bottom = np.broadcast_to(g_v_bottom, (nx,))
    g_v_top = np.broadcast_to(g_v_top, (nx,))
    wall_coefficient = 2 * dy * a + 3 * b

    for i_local in range(nx):
        i_padded = i_local + 1

        bottom_row = index(0, i_padded)

        A[bottom_row, index(0, i_padded)] = wall_coefficient
        A[bottom_row, index(1, i_padded)] = -4 * b
        A[bottom_row, index(2, i_padded)] = b
        rhs_v[bottom_row] = (2 * dy * g_v_bottom[i_local]
                             + dt * (wall_coefficient * grad_phi_y_n[0, i_padded] 
                             - 4 * b * grad_phi_y_n[1, i_padded] + b * grad_phi_y_n[2, i_padded]))

        top_row = index(ny, i_padded)

        A[top_row, index(ny, i_padded)] = wall_coefficient
        A[top_row, index(ny - 1, i_padded)] = -4 * b
        A[top_row, index(ny - 2, i_padded)] = b
        rhs_v[top_row] = (2 * dy * g_v_top[i_local]
                          + dt * (wall_coefficient * grad_phi_y_n[ny, i_padded] 
                          - 4 * b * grad_phi_y_n[ny - 1, i_padded] + b * grad_phi_y_n[ny - 2, i_padded]))

    return A.tocsr(), rhs_v


def solve_predictor_v(A_v, rhs_v, grid):
    v_star_flat = spsolve(A_v, rhs_v)
    return v_star_flat.reshape(grid.v_padded_shape)


def assemble_pressure_correction(u_star, v_star, grid, dt,
                                 g_u_left, g_u_right, g_v_bottom, g_v_top,
                                 a=1, b=0):
    ny, nx = grid.ny, grid.nx
    dx, dy = grid.dx, grid.dy

    nrows, ncols = grid.phi_padded_shape
    n_unknowns = nrows * ncols

    A = lil_matrix((n_unknowns, n_unknowns), dtype=float)
    rhs_phi = np.zeros(n_unknowns)

    def index(j_padded, i_padded):
        return j_padded * ncols + i_padded

    divergence_star = divergence(u_star, v_star, grid)

    for j_local in range(ny):
        j_padded = j_local + 1

        for i_local in range(nx):
            i_padded = i_local + 1
            row = index(j_padded, i_padded)

            A[row, index(j_padded, i_padded)] = -2 * dt * (1 / dx**2 + 1 / dy**2)
            A[row, index(j_padded, i_padded - 1)] = dt / dx**2
            A[row, index(j_padded, i_padded + 1)] = dt / dx**2
            A[row, index(j_padded - 1, i_padded)] = dt / dy**2
            A[row, index(j_padded + 1, i_padded)] = dt / dy**2
            rhs_phi[row] = divergence_star[j_local, i_local]

    g_v_bottom = np.broadcast_to(g_v_bottom, (nx,))
    g_v_top = np.broadcast_to(g_v_top, (nx,))

    for i_local in range(nx):
        i_padded = i_local + 1
        bottom_row = index(0, i_padded)

        A[bottom_row, index(0, i_padded)] = -(2 * dy * a + 3 * b)
        A[bottom_row, index(1, i_padded)] = 2 * dy * a + 7 * b
        A[bottom_row, index(2, i_padded)] = -5 * b
        A[bottom_row, index(3, i_padded)] = b
        rhs_phi[bottom_row] = (-2 * dy**2 / dt * g_v_bottom[i_local]
                               + dy / dt * ((2 * dy * a + 3 * b) * v_star[0, i_padded] 
                               - 4 * b * v_star[1, i_padded] + b * v_star[2, i_padded]))

        top_row = index(ny + 1, i_padded)

        A[top_row, index(ny + 1, i_padded)] = -(2 * dy * a + 3 * b)
        A[top_row, index(ny, i_padded)] = 2 * dy * a + 7 * b
        A[top_row, index(ny - 1, i_padded)] = -5 * b
        A[top_row, index(ny - 2, i_padded)] = b
        rhs_phi[top_row] = (-2 * dy**2 / dt * g_v_top[i_local]
                            + dy / dt * ((2 * dy * a + 3 * b) * v_star[ny, i_padded] 
                            - 4 * b * v_star[ny - 1, i_padded] + b * v_star[ny - 2, i_padded]))

    g_u_left = np.broadcast_to(g_u_left, (ny,))
    g_u_right = np.broadcast_to(g_u_right, (ny,))

    for j_local in range(ny):
        j_padded = j_local + 1
        left_row = index(j_padded, 0)

        A[left_row, index(j_padded, 0)] = -(2 * dx * a + 3 * b)
        A[left_row, index(j_padded, 1)] = 2 * dx * a + 7 * b
        A[left_row, index(j_padded, 2)] = -5 * b
        A[left_row, index(j_padded, 3)] = b
        rhs_phi[left_row] = (-2 * dx**2 / dt * g_u_left[j_local]
                             + dx / dt * ((2 * dx * a + 3 * b) * u_star[j_padded, 0] 
                             - 4 * b * u_star[j_padded, 1] + b * u_star[j_padded, 2]))

        right_row = index(j_padded, nx + 1)

        A[right_row, index(j_padded, nx + 1)] = -(2 * dx * a + 3 * b)
        A[right_row, index(j_padded, nx)] = 2 * dx * a + 7 * b
        A[right_row, index(j_padded, nx - 1)] = -5 * b
        A[right_row, index(j_padded, nx - 2)] = b
        rhs_phi[right_row] = (-2 * dx**2 / dt * g_u_right[j_local]
                              + dx / dt * ((2 * dx * a + 3 * b) * u_star[j_padded, nx] 
                              - 4 * b * u_star[j_padded, nx - 1] + b * u_star[j_padded, nx - 2]))

    for j_padded in (0, ny + 1):
        for i_padded in (0, nx + 1):
            corner_row = index(j_padded, i_padded)
            A[corner_row, corner_row] = 1

    reference_row = index(1, 1)
    A[reference_row, :] = 0
    A[reference_row, reference_row] = 1
    rhs_phi[reference_row] = 0

    return A.tocsr(), rhs_phi


def solve_pressure_correction(A_phi, rhs_phi, grid):
    phi_np1_flat = spsolve(A_phi, rhs_phi)
    return phi_np1_flat.reshape(grid.phi_padded_shape)