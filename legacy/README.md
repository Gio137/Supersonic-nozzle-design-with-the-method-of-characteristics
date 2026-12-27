# Legacy MATLAB version

`nozzle_design.m` is the first version of this project, written in MATLAB.
It already contained the core of the method (corner fan, interior and axis
points, wave-cancelling wall, isentropic area-ratio check).

The Python package in `src/moc_nozzle/` rewrote it and added:

- clustered fan spacing near M = 1 (10 to 50 times smaller error at the same N)
- a second, independent wall construction based on mass conservation
- marching along the C+ lines in the order of Anderson's Table 11.1
- one function per unit process
- a convergence study, validation tests, field maps and a step-by-step animation

It is kept here to show how the project evolved; it is not maintained.
