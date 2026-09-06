# Unit-commitment bracket

Generator `classic`, fresh instances (seed block 262000+), matched budget 2.0 s per arm, arms interleaved per instance; reference = `uc-milp-highs` at 300.0 s, exact where proven. `gap` is percent above the reference; paired gains are instance-paired with a 10 000-resample bootstrap interval (positive = the first arm is cheaper).

| size | n | reference proven | priority gap % | ils gap % | highs@B gap % | ils vs priority | highs vs priority | ils vs highs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `g50h24` | 12 | 12/12 | +0.548 | +0.040 | +0.000 | +0.504 (+0.326 .. +0.698), wins 100% | +0.544 (+0.360 .. +0.749), wins 100% | -0.040 (-0.056 .. -0.027), wins 0% |
| `g100h24` | 12 | 12/12 | +0.373 | +0.075 | +0.023 | +0.296 (+0.197 .. +0.403), wins 100% | +0.348 (+0.238 .. +0.473), wins 100% | -0.052 (-0.084 .. -0.028), wins 8% |
| `g200h24` | 12 | 12/12 | +0.189 | +0.110 | +0.210 | +0.079 (+0.051 .. +0.108), wins 100% | -0.021 (-0.090 .. +0.051), wins 42% | +0.100 (+0.042 .. +0.155), wins 83% |
| `g400h24` | 12 | 12/12 | +0.184 | +0.122 | +46.277 | +0.063 (+0.025 .. +0.127), wins 100% | -46.008 (-48.091 .. -43.907), wins 0% | +31.509 (+30.506 .. +32.484), wins 100% |
