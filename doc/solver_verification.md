# Solver verification studies

All cases use a unit square, Re = 100, unit lid speed, and dx = dy.
The fixed-grid studies, transient snapshot, and time histories use N = 32.
Tests print numerical checks; the plotting script writes PDF figures.

| Study | Controlled quantities | Varied quantity | RMS comparison |
| --- | --- | --- | --- |
| Time refinement | N = 32, final time 0.125 | dt = 1/16 through 1/4096 by halving | Successive dt and dt/2 solutions on identical physical nodes |
| Grid refinement | Lid CFL = 0.25, final time 0.125 | N = 4, 8, 16, 32, 64, 128, 256, 512, 1024 | Successive grids, after averaging fine faces onto coarse faces |
| CFL sensitivity | N = 32, final time 10 | Lid CFL = 0.25, 0.5, 0.8, 1, 1.25, 1.6, 2, 2.5 | Each solution against the additional CFL = 0.125 reference |

RMS means the square root of the mean squared difference over physical
field entries. Ghost values are excluded. Both refinement studies also
compare the pressure pi = phi - dt/(2 Re) Laplacian(phi), Eq. (17.196),
after removing its mean. Pressure is first order in time because the scheme
treats it with an implicit Euler step, Eq. (17.193).

The lid corners are singular: the moving lid meets stationary side walls.
Over the whole cavity this limits the velocity to first order and stops the
pressure difference from decreasing at all. The grid plot
therefore leaves a 1/32 x 1/32 box at each top corner (0.2% of the area in
total) out of all three differences. Outside those boxes u and v are second
order (2.04 and 2.05 on the finest pair). For u and v the boxes contain no
interior points below the plotted N = 128, so the coarser points include the
corners. The order of pi is 1.61 on the finest pair; it should fall toward
one because dt is proportional to dx and pi is first order in time.

There are eight comparison cases per study. The grid plot labels the
finer mesh in each pair: 8 through 1024. Since the domain length is one,
the plotted N equals 1/dx of that finer mesh. Face averaging maps the two
fine faces spanning each coarse face to its center; this restriction has
its own second-order approximation error. This is a combined space and
time study because fixed CFL makes dt proportional to dx.

The CFL here is the **lid-based** value U_lid dt/dx. It is not the maximum
two-dimensional local advective CFL. All chosen CFL values give an exact
integer step count at final time 10. No rounding changes the time step.
A divergent case has no final-time RMS value and is marked unstable.
A finite run alone does not prove stability or accuracy.

The src solver with stored matrix factors runs every case up to N = 256.
In the saved grid refinement figure, N = 512 and 1024 used a transform
solver that solves the same equations and matches src to rounding error.
Running N = 1024 with src needs more than 8 GB of memory. Completed runs are
cached in the system temporary directory, in a folder named after the
contents of src and the test file, so edited code never reuses old results.

## Cavity runs and published values

src/run_cavity.py runs Re = 100, 400, 1000 to steady state: the largest
|du/dt| and |dv/dt| stay below 1e-6 for 20 steps. scripts/plot_cavity.py
compares the centerline velocities with two published computations.

| Source | Reynolds numbers | Their method | Files |
| --- | --- | --- | --- |
| Ghia, Ghia, and Shin (1982), Tables I and II | 100, 400, 1000 | Second-order finite differences, 129 x 129 points | ghia_u_centerline.csv, ghia_v_centerline.csv |
| Botella and Peyret (1998), Tables 9 and 10 | 1000 | Chebyshev spectral, N = 160 | botella_u_centerline.csv, botella_v_centerline.csv |

N = 128 cells matches the Ghia grid. The Ghia value v = -0.23827 at
Re = 400, x = 0.9063 is omitted as a likely misprint. The Botella lid moves
in the negative x direction, so their values are mirrored.

Figures without tables can be compared by eye. The contour figures use the
published levels, given at the top of scripts/plot_cavity.py.

| Project figure | Published figure |
| --- | --- |
| cavity_centerlines, u and v profiles | Ghia Fig. 2 |
| cavity_contours, streamlines | Ghia Fig. 3; Botella Fig. 1 at Re = 1000 |
| cavity_contours, vorticity | Ghia Fig. 4; Botella Fig. 2 at Re = 1000 |
| cavity_contours, pressure | Botella Fig. 3 at Re = 1000 |
| cavity_velocity, cell-center speed | NASA WIND Mach number contours, Figs. 4 and 6, at Re = 100 and 400 |

Vorticity is dv/dx - du/dy, so the clockwise primary vortex is negative.
Ghia prints it as positive. The Botella figures are mirrored left to right,
which also reverses their signs of stream function and vorticity.
