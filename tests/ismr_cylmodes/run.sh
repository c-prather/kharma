#!/bin/bash
set -euo pipefail

BASE=../..

# ISMR cylindrical linear modes: the cylmodes m=1 Alfven wave with an internal
# SMR band (pars/tests/ismr_cylmodes.par, <ismr> nlevels=2) at the inner radial
# boundary.  Exercises ISMR::FixFlux's cylindrical (axis) treatment: coarse
# azimuthal groups, effective face fluxes, B_CT derefinement, and the
# axis-aware polar-face rule.  Checks that the solution stays stable and the
# band's wake converges away.
#
# NOTE: ISMR requires the whole azimuthal wrap in one block, so unlike
# tests/cylmodes the blocks here subdivide x1 only.

exit_code=0

ALL_RES="48,64,96"

for res in ${ALL_RES//,/ }
do
    half=$(( res / 2 ))
    $BASE/run.sh -d . -i $BASE/pars/tests/ismr_cylmodes.par debug/verbose=2 \
        parthenon/output0/dt=1000. \
        parthenon/mesh/nx1=$res parthenon/mesh/nx2=$res parthenon/mesh/nx3=1 \
        parthenon/meshblock/nx1=$half parthenon/meshblock/nx2=$res parthenon/meshblock/nx3=1 \
        >log_ismr_cyl_${res}.txt 2>&1
    mv cylmodes.out0.final.phdf ismr_cyl_${res}_end.phdf
done

check_code=0
python3 check.py $ALL_RES || check_code=$?
if [[ $check_code != 0 ]]; then
    echo "ISMR cylindrical modes test FAIL: $check_code"
    exit_code=1
else
    echo "ISMR cylindrical modes test success"
fi

exit $exit_code
