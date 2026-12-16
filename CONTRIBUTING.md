# Contributing to RoboPhysics

Bug reports, small runnable examples, documentation fixes and measured
comparisons are welcome. [Search the issues](https://github.com/RoboGoGoGo/RoboPhysics/issues)
for related work or open a new issue with a minimal example.

## Local setup

Fork [RoboPhysics](https://github.com/RoboGoGoGo/RoboPhysics) on GitHub if
you plan to submit a pull request. Clone your fork or use this public
checkout to try a change locally. Use Python 3.10 or newer.

```sh
git clone https://github.com/RoboGoGoGo/RoboPhysics.git
cd RoboPhysics
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[fast]'
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`.
The editable install uses the code in your checkout. See
[installation options](docs/README.md#choose-an-installation) for CUDA
and [validation](docs/validation.md) for optional comparison tools.

## Test locally

Run these commands from the repository root. The first run can take
longer while Numba compiles kernels.

```sh
python -m unittest discover -s tests -v
python -m benchmarks.validation --quick --output build/quick.json
```

The quick suite checks 15 CPU cases without downloading datasets.
Some unit tests skip when optional dependencies or hardware are absent.
To focus on the task API, run `python -m unittest discover -s tests -p 'test_task*.py' -v`.
To exercise the Python implementation in a POSIX shell, run
`NUMBA_DISABLE_JIT=1 python -m unittest discover -s tests -v`.

For changes to a solver, check the relevant [validation cases](docs/validation.md)
at the original and a smaller timestep. For a documentation change, try
the edited example in the environment it describes and follow its links.

## Report a problem

Include the smallest script or task JSON that reproduces the issue and
describe what you expected and observed. For a simulation discrepancy,
give the quantity and units, seed, timestep, solver settings and first
step where the results diverge. Include the output of `git rev-parse HEAD`
for a checkout, or `python -m pip freeze` for installed versions after
removing unrelated packages and any credentials or private paths.
For CUDA, include the GPU model and driver version.

## Submit a change

Create a branch, make a focused change and open a pull request against
`main`. Explain the behavior you changed and list the commands you ran,
including skipped checks. Add a regression test for a bug when possible.
For performance results, report hardware, batch size, precision, warm-up
and whether the timings include rendering or transfers.

Link to the source and license for any new measurement data or model
parameters. Keep generated recordings and large benchmark outputs local
unless they are needed to reproduce the change.
