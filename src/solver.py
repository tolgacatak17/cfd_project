"""Fractional-step time integration for the lid-driven cavity."""

import numpy as np

from src.boundary_conditions import apply_velocity_ghost_bcs, apply_velocity_wall_bcs
from src.operators import convective_u, convective_v
from src.operators import laplace_u, laplace_v, gradient_x, gradient_y
from src.linear_systems import assemble_predictor_u, assemble_predictor_v
from src.linear_systems import solve_predictor_u, solve_predictor_v
from src.linear_systems import assemble_pressure_correction, solve_pressure_correction


def initialize_state(grid):
    """Initialize the padded fields and apply the cavity velocity conditions."""

    # Zero initial fields
    u_n = np.zeros(grid.u_padded_shape)
    v_n = np.zeros(grid.v_padded_shape)
    phi_n = np.zeros(grid.phi_padded_shape)

    # Velocity ghost and wall values
    apply_velocity_ghost_bcs(u_n, v_n, grid, a=1, b=0,\
                             g_u_bottom=0, g_u_top=1, g_v_left=0, g_v_right=0)
    apply_velocity_wall_bcs(u_n, v_n, grid, a=1, b=0,\
                            g_u_left=0, g_u_right=0, g_v_bottom=0, g_v_top=0)

    return u_n, v_n, phi_n


def startup_heun(u_0, v_0, phi_0, grid, dt, Re):
    """Advance the first step with Heun convection and CN diffusion."""

    # Initial convection, diffusion, and pressure gradients
    N_u_0 = convective_u(u_0, v_0, grid)
    N_v_0 = convective_v(u_0, v_0, grid)

    L_u_0 = laplace_u(u_0, grid)
    L_v_0 = laplace_v(v_0, grid)

    grad_phi_x_0 = gradient_x(phi_0, grid)
    grad_phi_y_0 = gradient_y(phi_0, grid)

    # Predictor matrices and boundary rows without AB2 convection
    zero_N_u = np.zeros_like(N_u_0)
    zero_N_v = np.zeros_like(N_v_0)

    A_u_E, rhs_u_E = assemble_predictor_u(u_0, zero_N_u, zero_N_u, L_u_0, grad_phi_x_0, grid, dt, Re,\
                                          g_u_bottom=0, g_u_top=1, g_u_left=0, g_u_right=0)

    A_v_E, rhs_v_E = assemble_predictor_v(v_0, zero_N_v, zero_N_v, L_v_0, grad_phi_y_0, grid, dt, Re,\
                                          g_v_left=0, g_v_right=0, g_v_bottom=0, g_v_top=0)

    # Provisional Heun convection contribution
    rhs_u_E.reshape(grid.u_padded_shape)[1:-1, 1:-1] += dt * N_u_0
    rhs_v_E.reshape(grid.v_padded_shape)[1:-1, 1:-1] += dt * N_v_0

    u_star_E = solve_predictor_u(A_u_E, rhs_u_E, grid)
    v_star_E = solve_predictor_v(A_v_E, rhs_v_E, grid)

    # Provisional pressure correction and velocity projection
    A_phi_E, rhs_phi_E = assemble_pressure_correction(u_star_E, v_star_E, grid, dt,\
                                                      g_u_left=0, g_u_right=0, g_v_bottom=0, g_v_top=0)

    phi_E = solve_pressure_correction(A_phi_E, rhs_phi_E, grid)

    u_E = u_star_E - dt * gradient_x(phi_E, grid)
    v_E = v_star_E - dt * gradient_y(phi_E, grid)
    apply_velocity_ghost_bcs(u_E, v_E, grid, g_u_top=1)

    # Convection evaluated at the provisional endpoint
    N_u_E = convective_u(u_E, v_E, grid)
    N_v_E = convective_v(u_E, v_E, grid)

    N_u_average = (N_u_0 + N_u_E) / 2
    N_v_average = (N_v_0 + N_v_E) / 2

    # Accepted predictor RHS with Heun-averaged convection
    rhs_u_1 = rhs_u_E.copy()
    rhs_v_1 = rhs_v_E.copy()

    rhs_u_1.reshape(grid.u_padded_shape)[1:-1, 1:-1] += dt * (N_u_average - N_u_0)
    rhs_v_1.reshape(grid.v_padded_shape)[1:-1, 1:-1] += dt * (N_v_average - N_v_0)

    u_star_1 = solve_predictor_u(A_u_E, rhs_u_1, grid)
    v_star_1 = solve_predictor_v(A_v_E, rhs_v_1, grid)

    # Accepted pressure correction and velocity projection
    A_phi_1, rhs_phi_1 = assemble_pressure_correction(u_star_1, v_star_1, grid, dt,\
                                                      g_u_left=0, g_u_right=0, g_v_bottom=0, g_v_top=0)

    phi_1 = solve_pressure_correction(A_phi_1, rhs_phi_1, grid)

    u_1 = u_star_1 - dt * gradient_x(phi_1, grid)
    v_1 = v_star_1 - dt * gradient_y(phi_1, grid)
    apply_velocity_ghost_bcs(u_1, v_1, grid, g_u_top=1)

    # Convection history for the first AB2 step
    N_u_1 = convective_u(u_1, v_1, grid)
    N_v_1 = convective_v(u_1, v_1, grid)

    return u_1, v_1, phi_1, N_u_1, N_v_1, N_u_0, N_v_0


def advance_ab2(u_n, v_n, phi_n, N_u_n, N_v_n, N_u_previous, N_v_previous, grid, dt, Re, factors=None):
    """Advance one step with AB2 convection and CN diffusion."""

    # Optional stored matrix factors
    lu_u, lu_v, lu_phi = (None, None, None) if factors is None else factors

    # Current diffusion and pressure gradients
    L_u_n = laplace_u(u_n, grid)
    L_v_n = laplace_v(v_n, grid)

    grad_phi_x_n = gradient_x(phi_n, grid)
    grad_phi_y_n = gradient_y(phi_n, grid)

    # AB2 predictor systems
    A_u, rhs_u = assemble_predictor_u(u_n, N_u_n, N_u_previous, L_u_n, grad_phi_x_n, grid, dt, Re,\
                                      g_u_bottom=0, g_u_top=1, g_u_left=0, g_u_right=0)

    A_v, rhs_v = assemble_predictor_v(v_n, N_v_n, N_v_previous, L_v_n, grad_phi_y_n, grid, dt, Re,\
                                      g_v_left=0, g_v_right=0, g_v_bottom=0, g_v_top=0)

    u_star = solve_predictor_u(A_u, rhs_u, grid, lu_u)
    v_star = solve_predictor_v(A_v, rhs_v, grid, lu_v)

    # Pressure correction and velocity projection
    A_phi, rhs_phi = assemble_pressure_correction(u_star, v_star, grid, dt,\
                                                  g_u_left=0, g_u_right=0, g_v_bottom=0, g_v_top=0)

    phi_np1 = solve_pressure_correction(A_phi, rhs_phi, grid, lu_phi)

    u_np1 = u_star - dt * gradient_x(phi_np1, grid)
    v_np1 = v_star - dt * gradient_y(phi_np1, grid)
    apply_velocity_ghost_bcs(u_np1, v_np1, grid, g_u_top=1)

    # Convection at the corrected new-time velocity
    N_u_np1 = convective_u(u_np1, v_np1, grid)
    N_v_np1 = convective_v(u_np1, v_np1, grid)

    return u_np1, v_np1, phi_np1, N_u_np1, N_v_np1