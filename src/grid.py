import numpy as np


class Grid2D:
    """Uniform Cartesian staggered grid."""

    def __init__(self, nx, ny, lx, ly):
        # Input validation
        if not isinstance(nx, (int, np.integer)) or isinstance(nx, bool) or nx < 1:
            raise ValueError("nx must be a positive integer")
        if not isinstance(ny, (int, np.integer)) or isinstance(ny, bool) or ny < 1:
            raise ValueError("ny must be a positive integer")

        # Domain-length validation
        if not np.isfinite(lx) or lx <= 0:
            raise ValueError("lx must be finite and positive")
        if not np.isfinite(ly) or ly <= 0:
            raise ValueError("ly must be finite and positive")

        self.nx = nx
        self.ny = ny
        self.lx = lx
        self.ly = ly

        # Grid spacing
        self.dx = lx / nx
        self.dy = ly / ny

        # Primary coordinates
        self.x_primary = np.linspace(0.0, lx, nx + 1)
        self.y_primary = np.linspace(0.0, ly, ny + 1)

        # Dual coordinates
        self.x_dual = (self.x_primary[:-1] + self.x_primary[1:]) / 2
        self.y_dual = (self.y_primary[:-1] + self.y_primary[1:]) / 2

        # Ghost coordinates
        self.x_dual_with_ghosts = np.concatenate(
            ([self.x_dual[0] - self.dx],
             self.x_dual,
             [self.x_dual[-1] + self.dx])
        )
        self.y_dual_with_ghosts = np.concatenate(
            ([self.y_dual[0] - self.dy],
             self.y_dual,
             [self.y_dual[-1] + self.dy])
        )

        # Physical field shapes [ny, nx]
        self.phi_shape = (ny, nx)
        self.u_shape = (ny, nx + 1)
        self.v_shape = (ny + 1, nx)

        # Padded field shapes
        self.phi_padded_shape = (ny + 2, nx + 2)
        self.u_padded_shape = (ny + 2, nx + 1)
        self.v_padded_shape = (ny + 1, nx + 2)

        # Physical-array slices
        self.phi_physical = (slice(1, -1), slice(1, -1))
        self.u_physical = (slice(1, -1), slice(None))
        self.v_physical = (slice(None), slice(1, -1))
