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
field entries. Ghost values are excluded. The temporal study also compares
phi with its reference fixed at the same physical cell.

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

The transform solves in tests/solver_studies.py solve the same Dirichlet
CN predictor and pressure-projection equations. The tests compare their
startup and three AB2 steps against the production sparse solves at
N = 8, 16, 32. They allow the large grid study to finish without repeated
sparse factorizations. Completed runs are cached in the system temporary
directory under cfd_solver_studies_v2. The production source is unchanged.

The cavity starts impulsively and the moving lid meets stationary side
walls. The measured global spatial rate need not match the smooth-field
operator rate on coarse meshes. Published benchmark comparison and the
final steady-state grid study remain separate validation work.
