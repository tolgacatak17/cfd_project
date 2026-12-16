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
therefore leaves a 0.25 x 0.25 box at each top corner out of all three
differences. Outside those boxes u and v are second order (2.00 and 2.01 on
the finest pair). The order of pi falls toward one because dt is
proportional to dx and pi is first order in time.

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
N = 512 and 1024 use the transform solver in tests/test_solver.py, which
solves the same predictor and pressure equations. The tests compare its
startup and three AB2 steps against src at N = 8, 16, 32. Completed runs are
cached in the system temporary directory, in a folder named after the
contents of src and the test file, so edited code never reuses old results.

Published benchmark comparison and the final steady-state grid study remain
separate validation work.
