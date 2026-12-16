import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu, spsolve

from src.operators import divergence


def assemble_predictor_u(u_n, N_u_n, N_u_previous, L_u_n, grad_phi_x_n,
                         grid, dt, Re, g_u_bottom, g_u_top,
                         g_u_left, g_u_right, a=1, b=0):
    """Assemble the sparse u-predictor system."""
    # Grid dimensions and flattened unknown count
    ny, nx = grid.ny, grid.nx
    dx, dy = grid.dx, grid.dy

    nrows, ncols = grid.u_padded_shape
    n_unknowns = nrows * ncols

    # Sparse matrix triplets and right-hand side
    matrix_rows = []
    matrix_columns = []
    matrix_values = []
    rhs_u = np.zeros(n_unknowns)

    alpha_x = dt / (2 * Re * dx**2)
    alpha_y = dt / (2 * Re * dy**2)

    # Interior momentum rows, Eq. (17.213)
    j_padded = np.arange(1, ny + 1)[:, None]
    i_padded = np.arange(1, nx)[None, :]
    j_local = j_padded - 1
    i_local = i_padded - 1
    rows = (j_padded * ncols + i_padded).ravel()

    matrix_rows.append(np.tile(rows, 5))
    matrix_columns.append(np.concatenate((rows, rows - 1, rows + 1, rows - ncols, rows + ncols)))
    matrix_values.append(np.repeat((1 + 2 * alpha_x + 2 * alpha_y, -alpha_x, -alpha_x, -alpha_y, -alpha_y), rows.size))

    rhs_u[rows] = (u_n[j_padded, i_padded]
                   + (dt / 2) * (3 * N_u_n[j_local, i_local] - N_u_previous[j_local, i_local])
                   + (dt / (2 * Re)) * L_u_n[j_local, i_local]).ravel()

    # Bottom and top predictor ghost rows, Eq. (17.225)
    i_padded = np.arange(nx + 1)
    bottom_rows = i_padded
    top_rows = (ny + 1) * ncols + i_padded

    matrix_rows.append(np.concatenate((bottom_rows, bottom_rows, top_rows, top_rows)))
    matrix_columns.append(np.concatenate((bottom_rows, bottom_rows + ncols, top_rows, top_rows - ncols)))
    matrix_values.append(np.repeat((a * dy + 2 * b, a * dy - 2 * b, a * dy + 2 * b, a * dy - 2 * b), nx + 1))

    g_u_bottom = np.broadcast_to(g_u_bottom, (nx + 1,))
    g_u_top = np.broadcast_to(g_u_top, (nx + 1,))

    rhs_u[bottom_rows] = (2 * dy * g_u_bottom
                          + dt * ((a * dy + 2 * b) * grad_phi_x_n[0, :]
                                  + (a * dy - 2 * b) * grad_phi_x_n[1, :]))
    rhs_u[top_rows] = (2 * dy * g_u_top
                       + dt * ((a * dy + 2 * b) * grad_phi_x_n[ny + 1, :]
                               + (a * dy - 2 * b) * grad_phi_x_n[ny, :]))

    # Left and right predictor wall rows, Eq. (17.231)
    j_padded = np.arange(1, ny + 1)
    left_rows = j_padded * ncols
    right_rows = j_padded * ncols + nx

    matrix_rows.append(np.concatenate((left_rows, left_rows, left_rows, right_rows, right_rows, right_rows)))
    matrix_columns.append(np.concatenate((left_rows, left_rows + 1, left_rows + 2, right_rows, right_rows - 1, right_rows - 2)))
    matrix_values.append(np.repeat((2 * dx * a + 3 * b, -4 * b, b, 2 * dx * a + 3 * b, -4 * b, b), ny))

    g_u_left = np.broadcast_to(g_u_left, (ny,))
    g_u_right = np.broadcast_to(g_u_right, (ny,))

    rhs_u[left_rows] = (2 * dx * g_u_left
                        + dt * ((2 * dx * a + 3 * b) * grad_phi_x_n[j_padded, 0]
                                - 4 * b * grad_phi_x_n[j_padded, 1] + b * grad_phi_x_n[j_padded, 2]))
    rhs_u[right_rows] = (2 * dx * g_u_right
                         + dt * ((2 * dx * a + 3 * b) * grad_phi_x_n[j_padded, nx]
                                 - 4 * b * grad_phi_x_n[j_padded, nx - 1] + b * grad_phi_x_n[j_padded, nx - 2]))

    # Convert assembled triplets to CSR format
    A = coo_matrix((np.concatenate(matrix_values),
                    (np.concatenate(matrix_rows), np.concatenate(matrix_columns))),
                   shape=(n_unknowns, n_unknowns)).tocsr()
    A.eliminate_zeros()

    return A, rhs_u


def solve_predictor_u(A_u, rhs_u, grid, lu=None):
    """Solve the u-predictor system and restore the padded field shape."""
    u_star_flat = spsolve(A_u, rhs_u) if lu is None else lu.solve(rhs_u, trans="T")
    return u_star_flat.reshape(grid.u_padded_shape)


def assemble_predictor_v(v_n, N_v_n, N_v_previous, L_v_n, grad_phi_y_n,
                         grid, dt, Re, g_v_left, g_v_right,
                         g_v_bottom, g_v_top, a=1, b=0):
    """Assemble the sparse v-predictor system."""
    # Grid dimensions and flattened unknown count
    ny, nx = grid.ny, grid.nx
    dx, dy = grid.dx, grid.dy

    nrows, ncols = grid.v_padded_shape
    n_unknowns = nrows * ncols

    # Sparse matrix triplets and right-hand side
    matrix_rows = []
    matrix_columns = []
    matrix_values = []
    rhs_v = np.zeros(n_unknowns)

    alpha_x = dt / (2 * Re * dx**2)
    alpha_y = dt / (2 * Re * dy**2)

    # Interior momentum rows, Eq. (17.214)
    j_padded = np.arange(1, ny)[:, None]
    i_padded = np.arange(1, nx + 1)[None, :]
    j_local = j_padded - 1
    i_local = i_padded - 1
    rows = (j_padded * ncols + i_padded).ravel()

    matrix_rows.append(np.tile(rows, 5))
    matrix_columns.append(np.concatenate((rows, rows - 1, rows + 1, rows - ncols, rows + ncols)))
    matrix_values.append(np.repeat((1 + 2 * alpha_x + 2 * alpha_y, -alpha_x, -alpha_x, -alpha_y, -alpha_y), rows.size))

    rhs_v[rows] = (v_n[j_padded, i_padded]
                   + (dt / 2) * (3 * N_v_n[j_local, i_local] - N_v_previous[j_local, i_local])
                   + (dt / (2 * Re)) * L_v_n[j_local, i_local]).ravel()

    # Left and right predictor ghost rows, Eq. (17.225)
    j_padded = np.arange(ny + 1)
    left_rows = j_padded * ncols
    right_rows = j_padded * ncols + nx + 1

    matrix_rows.append(np.concatenate((left_rows, left_rows, right_rows, right_rows)))
    matrix_columns.append(np.concatenate((left_rows, left_rows + 1, right_rows, right_rows - 1)))
    matrix_values.append(np.repeat((a * dx + 2 * b, a * dx - 2 * b, a * dx + 2 * b, a * dx - 2 * b), ny + 1))

    g_v_left = np.broadcast_to(g_v_left, (ny + 1,))
    g_v_right = np.broadcast_to(g_v_right, (ny + 1,))

    rhs_v[left_rows] = (2 * dx * g_v_left
                        + dt * ((a * dx + 2 * b) * grad_phi_y_n[j_padded, 0]
                                + (a * dx - 2 * b) * grad_phi_y_n[j_padded, 1]))
    rhs_v[right_rows] = (2 * dx * g_v_right
                         + dt * ((a * dx + 2 * b) * grad_phi_y_n[j_padded, nx + 1]
                                 + (a * dx - 2 * b) * grad_phi_y_n[j_padded, nx]))

    # Bottom and top predictor wall rows, Eq. (17.231)
    i_padded = np.arange(1, nx + 1)
    bottom_rows = i_padded
    top_rows = ny * ncols + i_padded
    wall_coefficient = 2 * dy * a + 3 * b

    matrix_rows.append(np.concatenate((bottom_rows, bottom_rows, bottom_rows, top_rows, top_rows, top_rows)))
    matrix_columns.append(np.concatenate((bottom_rows, bottom_rows + ncols, bottom_rows + 2 * ncols,
                                          top_rows, top_rows - ncols, top_rows - 2 * ncols)))
    matrix_values.append(np.repeat((wall_coefficient, -4 * b, b, wall_coefficient, -4 * b, b), nx))

    g_v_bottom = np.broadcast_to(g_v_bottom, (nx,))
    g_v_top = np.broadcast_to(g_v_top, (nx,))

    rhs_v[bottom_rows] = (2 * dy * g_v_bottom
                          + dt * (wall_coefficient * grad_phi_y_n[0, i_padded]
                                  - 4 * b * grad_phi_y_n[1, i_padded] + b * grad_phi_y_n[2, i_padded]))
    rhs_v[top_rows] = (2 * dy * g_v_top
                       + dt * (wall_coefficient * grad_phi_y_n[ny, i_padded]
                               - 4 * b * grad_phi_y_n[ny - 1, i_padded] + b * grad_phi_y_n[ny - 2, i_padded]))

    # Convert assembled triplets to CSR format
    A = coo_matrix((np.concatenate(matrix_values),
                    (np.concatenate(matrix_rows), np.concatenate(matrix_columns))),
                   shape=(n_unknowns, n_unknowns)).tocsr()
    A.eliminate_zeros()

    return A, rhs_v


def solve_predictor_v(A_v, rhs_v, grid, lu=None):
    """Solve the v-predictor system and restore the padded field shape."""
    v_star_flat = spsolve(A_v, rhs_v) if lu is None else lu.solve(rhs_v, trans="T")
    return v_star_flat.reshape(grid.v_padded_shape)


def assemble_pressure_correction(u_star, v_star, grid, dt,
                                 g_u_left, g_u_right, g_v_bottom, g_v_top,
                                 a=1, b=0):
    """Assemble the sparse pressure-correction system."""
    # Grid dimensions and flattened unknown count
    ny, nx = grid.ny, grid.nx
    dx, dy = grid.dx, grid.dy

    nrows, ncols = grid.phi_padded_shape
    n_unknowns = nrows * ncols

    # Sparse matrix triplets and right-hand side
    matrix_rows = []
    matrix_columns = []
    matrix_values = []
    rhs_phi = np.zeros(n_unknowns)

    divergence_star = divergence(u_star, v_star, grid)

    # Interior Poisson rows, Eq. (17.219), excluding the reference point
    j_padded, i_padded = np.meshgrid(np.arange(1, ny + 1), np.arange(1, nx + 1), indexing="ij")
    keep = ~((j_padded == 1) & (i_padded == 1))
    j_padded = j_padded[keep]
    i_padded = i_padded[keep]
    j_local = j_padded - 1
    i_local = i_padded - 1
    rows = j_padded * ncols + i_padded

    matrix_rows.append(np.tile(rows, 5))
    matrix_columns.append(np.concatenate((rows, rows - 1, rows + 1, rows - ncols, rows + ncols)))
    matrix_values.append(np.repeat((-2 * dt * (1 / dx**2 + 1 / dy**2),
                                    dt / dx**2, dt / dx**2, dt / dy**2, dt / dy**2), rows.size))

    rhs_phi[rows] = divergence_star[j_local, i_local]

    # Bottom and top pressure-correction ghost rows, Eq. (17.238)
    i_padded = np.arange(1, nx + 1)
    bottom_rows = i_padded
    top_rows = (ny + 1) * ncols + i_padded

    matrix_rows.append(np.concatenate((bottom_rows, bottom_rows, bottom_rows, bottom_rows,
                                       top_rows, top_rows, top_rows, top_rows)))
    matrix_columns.append(np.concatenate((bottom_rows, bottom_rows + ncols, bottom_rows + 2 * ncols, bottom_rows + 3 * ncols,
                                          top_rows, top_rows - ncols, top_rows - 2 * ncols, top_rows - 3 * ncols)))
    matrix_values.append(np.repeat((-(2 * dy * a + 3 * b), 2 * dy * a + 7 * b, -5 * b, b,
                                    -(2 * dy * a + 3 * b), 2 * dy * a + 7 * b, -5 * b, b), nx))

    g_v_bottom = np.broadcast_to(g_v_bottom, (nx,))
    g_v_top = np.broadcast_to(g_v_top, (nx,))

    rhs_phi[bottom_rows] = (-2 * dy**2 / dt * g_v_bottom
                            + dy / dt * ((2 * dy * a + 3 * b) * v_star[0, i_padded]
                                         - 4 * b * v_star[1, i_padded] + b * v_star[2, i_padded]))
    rhs_phi[top_rows] = (2 * dy**2 / dt * g_v_top
                         - dy / dt * ((2 * dy * a + 3 * b) * v_star[ny, i_padded]
                                      - 4 * b * v_star[ny - 1, i_padded] + b * v_star[ny - 2, i_padded]))

    # Left and right pressure-correction ghost rows, Eq. (17.238)
    j_padded = np.arange(1, ny + 1)
    left_rows = j_padded * ncols
    right_rows = j_padded * ncols + nx + 1

    matrix_rows.append(np.concatenate((left_rows, left_rows, left_rows, left_rows,
                                       right_rows, right_rows, right_rows, right_rows)))
    matrix_columns.append(np.concatenate((left_rows, left_rows + 1, left_rows + 2, left_rows + 3,
                                          right_rows, right_rows - 1, right_rows - 2, right_rows - 3)))
    matrix_values.append(np.repeat((-(2 * dx * a + 3 * b), 2 * dx * a + 7 * b, -5 * b, b,
                                    -(2 * dx * a + 3 * b), 2 * dx * a + 7 * b, -5 * b, b), ny))

    g_u_left = np.broadcast_to(g_u_left, (ny,))
    g_u_right = np.broadcast_to(g_u_right, (ny,))

    rhs_phi[left_rows] = (-2 * dx**2 / dt * g_u_left
                          + dx / dt * ((2 * dx * a + 3 * b) * u_star[j_padded, 0]
                                       - 4 * b * u_star[j_padded, 1] + b * u_star[j_padded, 2]))
    rhs_phi[right_rows] = (2 * dx**2 / dt * g_u_right
                           - dx / dt * ((2 * dx * a + 3 * b) * u_star[j_padded, nx]
                                        - 4 * b * u_star[j_padded, nx - 1] + b * u_star[j_padded, nx - 2]))

    # Identity rows for unused corners and pressure reference
    corner_rows = np.array((0, nx + 1, (ny + 1) * ncols, (ny + 1) * ncols + nx + 1))
    reference_row = ncols + 1
    identity_rows = np.append(corner_rows, reference_row)

    matrix_rows.append(identity_rows)
    matrix_columns.append(identity_rows)
    matrix_values.append(np.ones(identity_rows.size))

    # Convert assembled triplets to CSR format
    A = coo_matrix((np.concatenate(matrix_values),
                    (np.concatenate(matrix_rows), np.concatenate(matrix_columns))),
                   shape=(n_unknowns, n_unknowns)).tocsr()
    A.eliminate_zeros()

    return A, rhs_phi


def solve_pressure_correction(A_phi, rhs_phi, grid, lu=None):
    """Solve the pressure-correction system and restore the padded field shape."""
    phi_np1_flat = spsolve(A_phi, rhs_phi) if lu is None else lu.solve(rhs_phi, trans="T")
    return phi_np1_flat.reshape(grid.phi_padded_shape)


def factor_systems(grid, dt, Re):
    """Factor the three constant matrices once for a fixed grid, dt, and Re."""
    u = np.zeros(grid.u_padded_shape)
    v = np.zeros(grid.v_padded_shape)
    N_u = np.zeros((grid.ny, grid.nx - 1))
    N_v = np.zeros((grid.ny - 1, grid.nx))

    # The fields only affect the right-hand sides, which are discarded here
    A_u, _ = assemble_predictor_u(u, N_u, N_u, N_u, u, grid, dt, Re, 0, 0, 0, 0)
    A_v, _ = assemble_predictor_v(v, N_v, N_v, N_v, v, grid, dt, Re, 0, 0, 0, 0)
    A_phi, _ = assemble_pressure_correction(u, v, grid, dt, 0, 0, 0, 0)

    # Transposed factors, as in spsolve, keep the rounding error in continuity small
    return splu(A_u.T.tocsc()), splu(A_v.T.tocsc()), splu(A_phi.T.tocsc())
