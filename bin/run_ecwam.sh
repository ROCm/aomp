#!/bin/bash
#
# run_ecwam.sh:
#   Build ecWAM (ECMWF ocean wave model) for the GPU with the AOMP
#   OpenMP-offload toolchain (amdclang, amdflang), then run the O96 test case
#   (preproc, preset, model) on one MPI rank and check the model against the
#   reference values of the test case.
#
# The sources are cloned into $AOMP_REPOS_TEST by clone_test.sh
# (see manifests/test_<version>.xml). Source repos:
#   https://github.com/ecmwf-ifs/ecwam      (branch develop)
#   https://github.com/ecmwf-ifs/field_api  (tag, field objects with device copies)
#   https://github.com/ecmwf-ifs/loki       (branch main, generates the GPU code)
#
# ecWAM requires ecbuild, fiat built with MPI, ecCodes and an MPI. Build the
# AOMP supplemental dependencies first with:
#   ./build_supp.sh rocmopenmpi fiat-mpi eccodes
#
# This script builds field_api and Loki (Python, installed with pip from PyPI
# into a venv at configure time, together with fypp) and then ecWAM with Loki
# transformations and OpenMP offload.
#
# The test data (forcings and bathymetry, about 30 MB) are taken from
# $ECWAM_DATA_DIR (default $AOMP_REPOS_TEST/ecwam-data) if it exists, else
# downloaded from https://sites.ecmwf.int/repository/ecwam into
# $ECWAM_CACHE_PATH (default: in the build dir, removed with every new build).
# The model checks the significant wave height against the reference values
# in the test yml and fails if they are not within the tolerance.
# Single and double precision are built and run, set ECWAM_DP=OFF for
# single precision only.
#
# Usage:
#   ./run_ecwam.sh          configure + build field_api, Loki, ecWAM + run test
#   ./run_ecwam.sh nocmake  skip CMake configure, rebuild ecWAM + run test
#   ./run_ecwam.sh rerun    skip build, just re-run the test
#

# --- Start standard header to set AOMP environment variables ----
realpath=$(realpath "$0")
thisdir=$(dirname "$realpath")
export AOMP_USE_CCACHE=0

# shellcheck disable=SC1091
. "$thisdir"/aomp_common_vars
# --- end standard header ----

# Offload kernel tracing is very noisy across a full test-suite; default off.
export LIBOMPTARGET_KERNEL_TRACE=${LIBOMPTARGET_KERNEL_TRACE:-0}

# Fail instead of silently falling back to the host if offloading does not work.
export OMP_TARGET_OFFLOAD=${OMP_TARGET_OFFLOAD:-MANDATORY}

# Setup AOMP variables
AOMP=${AOMP:-$HOME/rocm/srock/llvm}

# Use function to set and test AOMP_GPU
setaompgpu

# --- ecWAM specific variables (all overridable from the environment) -------

# Directory names the repos are cloned into (match manifest path=).
ECWAM_REPO=${ECWAM_REPO:-$AOMP_REPOS_TEST/ecwam}
FIELD_API_REPO=${FIELD_API_REPO:-$AOMP_REPOS_TEST/field_api}
LOKI_REPO=${LOKI_REPO:-$AOMP_REPOS_TEST/loki}
ECWAM_BUILD=${ECWAM_BUILD:-$ECWAM_REPO/build-aomp-$AOMP_GPU}

# GPU arch for the offload code. Defaults to detected AOMP_GPU.
GPU_ARCH=${GPU_ARCH:-$AOMP_GPU}

# Supplemental components built by build_supp.sh.
ECBUILD_INSTALL=${ECBUILD_INSTALL:-$AOMP_SUPP/ecbuild}
FIAT_INSTALL=${FIAT_INSTALL:-$AOMP_SUPP/fiat-mpi}
ECCODES_INSTALL=${ECCODES_INSTALL:-$AOMP_SUPP/eccodes}
OPENMPI_INSTALL=${OPENMPI_INSTALL:-$AOMP_SUPP/rocmopenmpi}

# Compiler flags
ECWAM_BUILD_TYPE=${ECWAM_BUILD_TYPE:-Bit}
# Must not be empty, otherwise fails
ECWAM_Fortran_FLAGS_BIT=${ECWAM_Fortran_FLAGS_BIT:-"-g -O2"}
ECWAM_OpenMP_FLAGS=${ECWAM_OpenMP_FLAGS:-"-O3 -ffast-real-mod -fopenmp --offload-arch=$GPU_ARCH"}

# Precisions: single precision always, double precision by default.
ECWAM_DP=${ECWAM_DP:-ON}
precisions="sp"
if [ "$ECWAM_DP" == "ON" ]; then
  precisions="sp dp"
fi

# GPU-aware MPI (halo exchange on device buffers). With one MPI rank there
# is no halo exchange, the code is only compiled.
ECWAM_GPU_AWARE_MPI=${ECWAM_GPU_AWARE_MPI:-ON}

# Test case, number of MPI ranks and OpenMP threads per rank.
ECWAM_TEST_CASE=${ECWAM_TEST_CASE:-etopo1_oper_an_fc_grib_restart_O96}
ECWAM_NRANKS=${ECWAM_NRANKS:-1}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}

# Test data: read-only search path, writable cache in the build dir.
ECWAM_DATA_DIR=${ECWAM_DATA_DIR:-$AOMP_REPOS_TEST/ecwam-data}
if [ -d "$ECWAM_DATA_DIR" ]; then
  export ECWAM_DATA_PATH=$ECWAM_DATA_DIR
else
  echo "WARNING: no test data at $ECWAM_DATA_DIR, they will be downloaded from sites.ecmwf.int"
fi
export ECWAM_CACHE_PATH=${ECWAM_CACHE_PATH:-$ECWAM_BUILD/cache}

# The ecWAM scripts start programs with srun if it exists; always use mpirun.
export LAUNCH=${LAUNCH:-"$OPENMPI_INSTALL/bin/mpirun -np $ECWAM_NRANKS --bind-to none"}

# Make the AOMP compilers and supplemental libraries visible to CMake and tests.
export PATH=$OPENMPI_INSTALL/bin:$AOMP/bin:$PATH
export LD_LIBRARY_PATH=$ECCODES_INSTALL/lib:$ECCODES_INSTALL/lib64:$OPENMPI_INSTALL/lib:$AOMP/lib:$LD_LIBRARY_PATH

# OpenMPI wrappers may have been built with another compiler.
export OMPI_CC=${OMPI_CC:-amdclang}
export OMPI_CXX=${OMPI_CXX:-amdclang++}
export OMPI_FC=${OMPI_FC:-amdflang}

AOMP_CMAKE=${AOMP_CMAKE:-cmake}
AOMP_CTEST=${AOMP_CTEST:-"$(dirname "$AOMP_CMAKE")/ctest"}
ECWAM_CTEST_ARGS=${ECWAM_CTEST_ARGS:-"--output-on-failure"}

for repo in "$ECWAM_REPO" "$FIELD_API_REPO" "$LOKI_REPO"; do
  if [ ! -d "$repo" ]; then
    echo "ERROR: sources not found at $repo"
    echo "       Run clone_test.sh first (needs manifest entries for ecwam, field_api and loki)."
    exit 1
  fi
done

if [ ! -d "$ECBUILD_INSTALL" ] || [ ! -d "$FIAT_INSTALL" ] || [ ! -d "$ECCODES_INSTALL" ] || [ ! -x "$OPENMPI_INSTALL/bin/mpirun" ]; then
  echo "ERROR: ecbuild, fiat-mpi, eccodes or rocmopenmpi not found at"
  echo "       $ECBUILD_INSTALL, $FIAT_INSTALL, $ECCODES_INSTALL, $OPENMPI_INSTALL"
  echo "       Build AOMP supplemental components first with build_supp.sh rocmopenmpi fiat-mpi eccodes,"
  echo "       or set ECBUILD_INSTALL, FIAT_INSTALL, ECCODES_INSTALL and OPENMPI_INSTALL."
  exit 1
fi

LOKI_BUILD=$ECWAM_BUILD/loki
LOKI_VENV=$LOKI_BUILD/loki_env
FIELD_API_BUILD=$ECWAM_BUILD/field_api
FIELD_API_INSTALL=$ECWAM_BUILD/field_api-install
ECWAM_BUILD_DIR=$ECWAM_BUILD/ecwam

# fypp (Fortran preprocessor for field_api and ecWAM, coming from Loki)
export PATH=$LOKI_VENV/bin:$PATH

ulimit -s unlimited

configure_loki() {
  local commit
  commit=$(git -C "$LOKI_REPO" rev-parse HEAD)
  echo "Configuring Loki $commit (venv $LOKI_VENV)"
  "$AOMP_CMAKE" -S "$LOKI_REPO" -B "$LOKI_BUILD" \
    -Decbuild_ROOT="$ECBUILD_INSTALL" \
    -DLOKI_ENABLE_NO_INSTALL=OFF \
    -DLOKI_ENABLE_TESTS=OFF || return 1
  "$LOKI_VENV/bin/python3" -m pip --disable-pip-version-check install --quiet fypp || return 1
}

configure_field_api() {
  echo "Configuring field_api $(git -C "$FIELD_API_REPO" describe --tags --always)"
  "$AOMP_CMAKE" -S "$FIELD_API_REPO" -B "$FIELD_API_BUILD" \
    -Decbuild_ROOT="$ECBUILD_INSTALL" \
    -Dfiat_ROOT="$FIAT_INSTALL" \
    -DCMAKE_INSTALL_PREFIX="$FIELD_API_INSTALL" \
    -DCMAKE_BUILD_TYPE="$ECWAM_BUILD_TYPE" \
    -DCMAKE_C_COMPILER=amdclang \
    -DCMAKE_Fortran_COMPILER=amdflang \
    -DOpenMP_Fortran_FLAGS="$ECWAM_OpenMP_FLAGS" \
    -DBUILD_SHARED_LIBS=OFF \
    -DENABLE_OMP_OFFLOAD=ON \
    -DENABLE_ACC=OFF \
    -DENABLE_SINGLE_PRECISION=ON \
    -DENABLE_DOUBLE_PRECISION=ON \
    -DENABLE_TESTS=OFF || return 1
  "$AOMP_CMAKE" --build "$FIELD_API_BUILD" -j"$AOMP_JOB_THREADS" || return 1
  "$AOMP_CMAKE" --install "$FIELD_API_BUILD" || return 1
}

configure_ecwam() {
  local with_dp=OFF
  [ "$ECWAM_DP" == "ON" ] && with_dp=ON
  local cmake_args=(
    -S "$ECWAM_REPO"
    -B "$ECWAM_BUILD_DIR"
    -Decbuild_ROOT="$ECBUILD_INSTALL"
    -Dfiat_ROOT="$FIAT_INSTALL"
    -Deccodes_ROOT="$ECCODES_INSTALL"
    -Dfield_api_ROOT="$FIELD_API_INSTALL"
    -Dloki_ROOT="$LOKI_BUILD"
    -DPython3_EXECUTABLE="$LOKI_VENV/bin/python3"
    -DCMAKE_BUILD_TYPE="$ECWAM_BUILD_TYPE"
    -DECBUILD_Fortran_FLAGS_BIT="$ECWAM_Fortran_FLAGS_BIT"
    -DCMAKE_C_COMPILER=amdclang
    -DCMAKE_CXX_COMPILER=amdclang++
    -DCMAKE_Fortran_COMPILER=amdflang
    -DMPI_C_COMPILER="$OPENMPI_INSTALL/bin/mpicc"
    -DMPI_Fortran_COMPILER="$OPENMPI_INSTALL/bin/mpifort"
    -DOpenMP_Fortran_FLAGS="$ECWAM_OpenMP_FLAGS"
    -DBUILD_SHARED_LIBS=OFF
    -DENABLE_MPI=ON
    -DENABLE_GPU_AWARE_MPI="$ECWAM_GPU_AWARE_MPI"
    -DENABLE_LOKI=ON
    -DLOKI_MODE=sccs-hoist
    -DENABLE_OMP_OFFLOAD=ON
    -DENABLE_ACC=OFF
    -DENABLE_HIPFORT=OFF
    -DENABLE_SINGLE_PRECISION=ON
    -DENABLE_DOUBLE_PRECISION="$with_dp"
    -DENABLE_TESTS=ON
  )
  echo "$AOMP_CMAKE ${cmake_args[*]}"
  "$AOMP_CMAKE" "${cmake_args[@]}"
}

build_ecwam() {
  "$AOMP_CMAKE" --build "$ECWAM_BUILD_DIR" -j"$AOMP_JOB_THREADS"
}

run_ecwam_ctest() {
  local prec=$1
  local name=ecwam_test_${ECWAM_TEST_CASE}_$prec
  local log=$ECWAM_BUILD/$name.log
  local model_log

  echo "=== ecWAM test $name: $ECWAM_NRANKS MPI rank(s), $OMP_NUM_THREADS OpenMP threads, GPU $GPU_ARCH ==="
  # shellcheck disable=SC2086
  "$AOMP_CTEST" --test-dir "$ECWAM_BUILD_DIR" -R "^${name}\$" $ECWAM_CTEST_ARGS > "$log" 2>&1
  ret=$?
  model_log=$(find "$ECWAM_BUILD_DIR" -path "*$name*/logs/model/stdout.log" 2>/dev/null | head -1)
  if [ -n "$model_log" ]; then
    grep -E "WAVEMDL STEP|Validating|SUCCESS|FAIL|Validation" "$model_log"
  fi
  if [ "$ret" -eq 0 ] && ! grep -q "Validation PASSED" "$model_log" 2>/dev/null; then
    echo "No \"Validation PASSED\" in $model_log"
    ret=1
  fi

  if [ "$ret" -ne 0 ]; then
    echo "ecWAM test $name FAILED, see $log"
    echo "ecwam-$prec" >> "$ECWAM_REPO"/failing-tests.txt
  else
    echo "ecwam-$prec" >> "$ECWAM_REPO"/passing-tests.txt
  fi
  return "$ret"
}

run_ecwam_tests() {
  local status=0 prec
  echo "=== ecWAM test configuration ==="
  echo "Build:        $ECWAM_BUILD_DIR"
  echo "Loki:         $(git -C "$LOKI_REPO" rev-parse --short HEAD)"
  echo "GPU arch:     $GPU_ARCH"
  echo "GPU-aware MPI: $ECWAM_GPU_AWARE_MPI"
  echo "Launch:       $LAUNCH"
  echo "Data:         ${ECWAM_DATA_PATH:-download} (cache $ECWAM_CACHE_PATH)"
  echo "=== End ecWAM test configuration ==="
  for prec in $precisions; do
    run_ecwam_ctest "$prec" || status=1
  done
  return "$status"
}

if [ "$1" == "rerun" ]; then
  cd "$ECWAM_REPO" || exit 1
  rm -f failing-tests.txt passing-tests.txt
  run_ecwam_tests
  exit $?
fi

cd "$ECWAM_REPO" || exit 1
rm -f make-fail.txt failing-tests.txt passing-tests.txt

if [ "$1" != "nocmake" ]; then
  echo "Configuring Loki, field_api and ecWAM with AOMP OpenMP offload for $GPU_ARCH"
  rm -rf "$ECWAM_BUILD"
  mkdir -p "$ECWAM_BUILD"
  if ! configure_loki; then
    echo "loki" >> make-fail.txt
    exit 1
  fi
  if ! configure_field_api; then
    echo "field_api" >> make-fail.txt
    exit 1
  fi
  if ! configure_ecwam; then
    echo "ecwam-configure" >> make-fail.txt
    exit 1
  fi
fi

echo "Building ecWAM"
if ! build_ecwam; then
  echo "ecwam" >> make-fail.txt
  exit 1
fi

run_ecwam_tests
exit $?
