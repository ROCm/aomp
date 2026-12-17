#!/bin/bash
function build_supp_help(){
/bin/cat 2>&1 <<"EOF"
#
#  Component system for AOMP developers and testers for both
#  prerequisit and supplemental components.
#  These are different that compiler build components such as libdevice
#  in that artifacts from these components are not installed into the
#  AOMP installation.  These components are not typically need by end
#  users but are needed to build the compiler or to test the compiler.
#
#  build_supp.sh : Script to build Supplemental components for compiler
#                  testing such as openmpi, hdf5, and silo.
#                  If used with no arg, all supplemental components
#                  listed by SUPPLEMENTAL_COMPONENTS will be built.
#                  If a single arg is given only that component will
#                  be built.
#
#  build_prereq.sh: Script to build prerequisite components for building
#                  the aomp compiler. This is symbolic link to build_supp.sh
#                  If used with no arg, all prerequisiste components
#                  listed by PREREQUISITE_COMPONENTS will be built.
#                  If a single arg is given only that component will
#                  be built.
#
# Applications or AOMP build scripts that need supplemental components
# can locate the latest version with $AOMP_SUPP/<component name>
# The default value for AOMP_SUPP is $HOME/local.
# Supplemental components are built with either the ROCm or AOMP
# compiler using this script. This script uses the AOMP environment
# variable to identify which LLVM to use.
#
# Directory structure for supplemental and prerequisite components:
#
# $AOMP_SUPP                           Base directory for all components
# $AOMP_SUPP/install/<cname>-<version> Download directory for version <version>
#                                      of component <cname>.
# $AOMP_SUPP/build/<cname>             Build directory for component <cname>
$ $AOMP_SUPP/build/cmdlog              File with log of all components built
# $AOMP_SUPP/<cname>                   Symbolic link to last intall directory
#                                      of component <cname>
#
# AOMP scripts that use component <cname> should find the installation
# in directory $AOMP_SUPP/<cname>.  For example the openmpi lib directory
# should be referenced as $AOMP_SUPP/<cname>/lib
#
# Known issues:
# - The _version name for each component must NOT have a "-" in it
#   because that is used to parse the version from the symbolic link.
# - One cannot build openmpi till one builds flang and installs into $AOMP.
#
EOF
}

SUPPLEMENTAL_COMPONENTS=${SUPPLEMENTAL_COMPONENTS:-openmpi silo hdf5 netcdf-c netcdf-fortran ecbuild fiat lapack fftw ninja xpmem ucx ucc rocmopenmpi hdf5-parallel fiat-mpi eccodes}

# rocsmilib and hwloc build invocation moved to build_rocm_sysdeps.sh (libdrm support). rocmsmi is dependent on libdrm and hwloc depends on rocmsmi.
PREREQUISITE_COMPONENTS=${PREREQUISITE_COMPONENTS:-cmake aqlprofile rocm-core}

# --- Start standard header to set AOMP environment variables ----
realpath=$(realpath "$0")
thisdir=$(dirname "$realpath")
. "$thisdir/aomp_common_vars"
# --- end standard header ----
FLANG=${FLANG:-flang}

function runcmd(){
   THISCMD=$1
   if [ "$DRYRUN" ] ; then
      echo "$THISCMD"
   else
      echo "$THISCMD"
      echo "$THISCMD" >>"$CMDLOGFILE"
      $THISCMD
      rc=$?
      if [ $rc != 0 ] ; then
         echo "ERROR:  The following command failed with return code $rc: "
         echo "        $THISCMD"
         exit $rc
      fi
   fi
}

function runcmdout(){
   THISCMD=$1
   OUTFILE=$2
   if [ "$DRYRUN" ] ; then
      echo "$THISCMD > $OUTFILE"
   else
      echo "$THISCMD > $OUTFILE"
      echo "$THISCMD > $OUTFILE" >>"$CMDLOGFILE"
      $THISCMD > "$OUTFILE"
      rc=$?
      if [ $rc != 0 ] ; then
         echo "ERROR:  The following command failed with return code $rc: "
         echo "        $THISCMD > $OUTFILE"
         exit $rc
      fi
   fi
}

function runcmdin(){
   THISCMD=$1
   INFILE=$2
   if [ "$DRYRUN" ] ; then
      echo "$THISCMD < $INFILE"
   else
      echo "$THISCMD < $INFILE"
      echo "$THISCMD < $INFILE" >>"$CMDLOGFILE"
      $THISCMD < "$INFILE"
      rc=$?
      if [ $rc != 0 ] ; then
         echo "ERROR:  The following command failed with return code $rc: "
         echo "        $THISCMD < $INFILE"
         exit $rc
      fi
   fi
}

function checkversion(){
  # inputs: $_cname, $_version, $_linkfrom
  # output: 0 (version already exists, can skip build), 1 (need to build)
  local _cname="$1"
  local _version="$2"
  local _linkfrom="$3"

  if [ -L "$_linkfrom" ] ; then
    existing_install_dir=$(readlink -f "$_linkfrom")
    if [ -d "$existing_install_dir" ] ; then 
      echo "Info: check '$existing_install_dir'"
      existing_version=${existing_install_dir##*/}      # remove directory
      existing_version=${existing_version##*-}          # remove name before version
      echo "Info: compare '$existing_version' to '$_version'"
      if [ "$existing_version" == "$_version" ] ; then 
        echo "Info: Skipping build for $_cname, version $_version already exists" 
        echo "# skipping build for $_cname, version $_version already exists" >>"$CMDLOGFILE"
        return 0
      else
        echo "Info: creating new version of $_cname $_version"
        echo "Info: creating new version of $_cname $_version" >>"$CMDLOGFILE"
      fi
    else
      echo "Info: Missing existing_install_dir $existing_install_dir, creating version of $_cname $_version"
      echo "# Missing existing_install_dir $existing_install_dir, creating version of $_cname $_version" >>"$CMDLOGFILE"
    fi
  fi
  return 1
}

function derive_rocm_path(){
  # Derive ROCM_PATH - for AOMP installations, AOMP itself is the ROCm root
  # Check if AOMP has ROCm headers (include/hip, include/rocm-core, etc.)
  if [ -d "$AOMP/include/hip" ] || [ -d "$AOMP/include/rocm-core" ] ; then
    ROCM_PATH=$AOMP
  elif [ -d "$AOMPHIP/include/hip" ] || [ -d "$AOMPHIP/include/rocm-core" ] ; then
    ROCM_PATH=$AOMPHIP
  elif [ -n "$LLVM_INSTALL_LOC" ] && [ -d "$LLVM_INSTALL_LOC/../../../include/hip" ] ; then
    # For standard ROCm installations: LLVM at $ROCM/lib/llvm
    ROCM_PATH=$(realpath "$LLVM_INSTALL_LOC/../../..")
  elif [ -d "$(realpath -m "$AOMP")/../../include/hip" ] ; then
    # Fallback: check parent of AOMP
    ROCM_PATH=$(realpath -m "$(realpath -m "$AOMP")"/../..)
  else
    echo "Error: Cannot determine ROCM_PATH."
    echo "       Expected ROCm headers at \$AOMP/include/hip or similar."
    echo "       AOMP=$AOMP"
    return 1
  fi
  ROCM_PATH=$(realpath "$ROCM_PATH")
  export HIPCC="$ROCM_PATH/bin/amdclang"
  return 0
}

function getaompcompiler(){
  if [ "$#" -ne "2" ]; then
    echo "Usage: ${FUNCNAME[0]} <primary> <fallback>"
    return 1
  fi
  local primary=$1
  local fallback=$2
  if [ -x "$AOMP/bin/$primary" ]; then
    echo "$AOMP/bin/$primary"
  elif [ -x "$AOMP/bin/$fallback" ]; then
    echo "$AOMP/bin/$fallback"
  else
    echo "ERROR: Cannot find $primary or $fallback under $AOMP/bin" >&2
    return 1
  fi
}

################################################################################
# XPMEM - Cross-Process Memory Access for high-performance shared memory
################################################################################
function buildxpmem(){
  local _cname="xpmem"
  local _version=2.7.4
  local _installdir=$AOMP_SUPP_INSTALL/$_cname-$_version
  local _linkfrom=$AOMP_SUPP/$_cname
  local _builddir=$AOMP_SUPP_BUILD/$_cname

  if checkversion "$_cname" "$_version" "$_linkfrom"; then
    return
  fi

  if [ -d "$_builddir" ] ; then
    runcmd "rm -rf $_builddir"
  fi
  runcmd "mkdir -p $_builddir"
  runcmd "cd $_builddir"
  runcmd "wget https://github.com/openucx/xpmem/archive/refs/tags/v$_version.tar.gz"
  runcmd "tar -xzf v$_version.tar.gz"
  runcmd "cd xpmem-$_version"
  if [ -d "$_installdir" ] ; then
    runcmd "rm -rf $_installdir"
  fi
  runcmd "mkdir -p $_installdir"
  runcmd "./autogen.sh"
  runcmd "./configure --prefix=$_installdir"
  runcmd "make -j${AOMP_JOB_THREADS}"
  runcmd "make install"
  if [ -L "$_linkfrom" ] ; then
    runcmd "rm $_linkfrom"
  fi
  runcmd "ln -sfr $_installdir $_linkfrom"
  echo "# $_linkfrom is now symbolic link to $_installdir " >>"$CMDLOGFILE"
}

################################################################################
# UCX - Unified Communication X for high-performance networking
################################################################################
function builducx(){
  local _cname="ucx"
  local _version=1.23.0
  local _drc="-rc4"             # "-" version for wget
  local _rc=${_drc//-/.}        # "." version for directory name / checkversion
  local _installdir=$AOMP_SUPP_INSTALL/$_cname-$_version$_rc
  local _linkfrom=$AOMP_SUPP/$_cname
  local _builddir=$AOMP_SUPP_BUILD/$_cname

  if checkversion "$_cname" "$_version$_rc" "$_linkfrom"; then
    return
  fi

  derive_rocm_path || return

  # Check if XPMEM is available
  if [ ! -d "$AOMP_SUPP/xpmem" ] ; then
    echo "Info: XPMEM not found at $AOMP_SUPP/xpmem, building it first..."
    buildxpmem
  fi
  XPMEM_PATH=$AOMP_SUPP/xpmem

  if checkversion "$_cname" "$_version$_rc" "$_linkfrom"; then
    return
  fi

  if [ -d "$_builddir" ] ; then
    runcmd "rm -rf $_builddir"
  fi
  runcmd "mkdir -p $_builddir"
  runcmd "cd $_builddir"
  runcmd "wget https://github.com/openucx/ucx/releases/download/v$_version$_drc/ucx-$_version.tar.gz"
  runcmd "tar -xzf ucx-$_version.tar.gz"
  if [[ "$_rc" != "" ]]; then   # make $_rc appear in directory name
    mv "ucx-$_version" "ucx-$_version$_rc"
  fi
  runcmd "cd ucx-$_version$_rc"
  runcmd "mkdir -p build"
  runcmd "cd build"
  if [ -d "$_installdir" ] ; then
    runcmd "rm -rf $_installdir"
  fi
  runcmd "mkdir -p $_installdir"

  # Configure UCX with ROCm and XPMEM support
  runcmd "../contrib/configure-release \
    --prefix=$_installdir \
    --with-rocm=$ROCM_PATH \
    --with-xpmem=$XPMEM_PATH \
    --without-cuda \
    --enable-mt \
    --enable-optimizations \
    --disable-logging \
    --disable-debug \
    --enable-assertions \
    --enable-params-check \
    --enable-examples"

  runcmd "make -j${AOMP_JOB_THREADS}"
  runcmd "make install"
  if [ -L "$_linkfrom" ] ; then
    runcmd "rm $_linkfrom"
  fi
  runcmd "ln -sfr $_installdir $_linkfrom"
  echo "# $_linkfrom is now symbolic link to $_installdir " >>"$CMDLOGFILE"
}

################################################################################
# UCC - Unified Collective Communication for collective operations
################################################################################
function builducc(){
  local _cname="ucc"
  local _version=1.6.0
  local _installdir=$AOMP_SUPP_INSTALL/$_cname-$_version
  local _linkfrom=$AOMP_SUPP/$_cname
  local _builddir=$AOMP_SUPP_BUILD/$_cname

  if checkversion "$_cname" "$_version" "$_linkfrom"; then
    return
  fi

  derive_rocm_path || return

  # Check if UCX is available
  if [ ! -d "$AOMP_SUPP/ucx" ] ; then
    echo "Info: UCX not found at $AOMP_SUPP/ucx, building it first..."
    builducx
  fi
  UCX_PATH=$AOMP_SUPP/ucx

  if checkversion "$_cname" "$_version" "$_linkfrom"; then
    return
  fi

  if [ -d "$_builddir" ] ; then
    runcmd "rm -rf $_builddir"
  fi
  runcmd "mkdir -p $_builddir"
  runcmd "cd $_builddir"
  runcmd "wget https://github.com/openucx/ucc/archive/refs/tags/v$_version.tar.gz"
  runcmd "tar -xzf v$_version.tar.gz"
  runcmd "cd ucc-$_version"
  if [ -d "$_installdir" ] ; then
    runcmd "rm -rf $_installdir"
  fi
  runcmd "mkdir -p $_installdir"
  runcmd "./autogen.sh"

  # Configure UCC with ROCm and UCX support
  runcmd "./configure \
    --prefix=$_installdir \
    --with-rocm=$ROCM_PATH \
    --with-ucx=$UCX_PATH"

  runcmd "make -j${AOMP_JOB_THREADS}"
  runcmd "make install"
  if [ -L "$_linkfrom" ] ; then
    runcmd "rm $_linkfrom"
  fi
  runcmd "ln -sfr $_installdir $_linkfrom"
  echo "# $_linkfrom is now symbolic link to $_installdir " >>"$CMDLOGFILE"
}

################################################################################
# OpenMPI build helper - shared infrastructure for openmpi and rocmopenmpi
# Usage: _buildopenmpi_impl <cname> <version> [extra_configure_opts...]
################################################################################
function _buildopenmpi_impl(){
  local _cname="$1"
  local _version="$2"
  shift 2
  local _extra_configure_opts="$*"
  local _release=v5.0
  local _installdir=$AOMP_SUPP_INSTALL/$_cname-$_version
  local _linkfrom=$AOMP_SUPP/$_cname
  local _builddir=$AOMP_SUPP_BUILD/$_cname

  # Not all builds, trunk for example, install clang into lib/llvm/bin. Fall back on $AOMP/bin.
  if [ ! -f "$LLVM_INSTALL_LOC/bin/${FLANG}" ] ; then
    LLVM_INSTALL_LOC=$AOMP
    if [ ! -f "$LLVM_INSTALL_LOC/bin/${FLANG}" ] ; then
      LLVM_INSTALL_LOC=$AOMP/lib/llvm
      if [ ! -f "$LLVM_INSTALL_LOC/bin/${FLANG}" ] ; then
        echo "Error: $_cname build cannot find ${FLANG} executable. Set AOMP to location of $FLANG "
        exit 1
      fi
    fi
  fi
  if [ ! -d "$AOMP_SUPP/hwloc" ] ; then
    echo "Error: 'build_supp.sh $_cname' requires that hwloc is installed at $AOMP_SUPP/hwloc"
    echo "       Please run 'build_supp.sh hwloc' "
    exit 1
  fi

  if checkversion "$_cname" "$_version" "$_linkfrom"; then
    return
  fi

  if [ -d "$_builddir" ] ; then
    runcmd "rm -rf $_builddir"
  fi
  runcmd "mkdir -p $_builddir"
  runcmd "cd $_builddir"
  runcmd "wget https://download.open-mpi.org/release/open-mpi/$_release/openmpi-$_version.tar.bz2"
  runcmd "bzip2 -d openmpi-$_version.tar.bz2"
  runcmd "tar -xf openmpi-$_version.tar"
  runcmd "cd openmpi-$_version"
  if [ -d "$_installdir" ] ; then
    runcmd "rm -rf $_installdir"
  fi
  runcmd "mkdir -p $_installdir"

  # Update configure to recognize flang
  runcmd "cp configure configure-orig"
  runcmdout "sed -e s/flang\s*)/flang*)/ configure-orig" configure

  # Configure with common options plus any extra options
  runcmd "./configure \
    --prefix=$_installdir \
    --with-hwloc=$AOMP_SUPP/hwloc \
    --with-hwloc-libdir=$AOMP_SUPP/hwloc/lib \
    OMPI_CC=$LLVM_INSTALL_LOC/bin/clang \
    OMPI_CXX=$LLVM_INSTALL_LOC/bin/clang++ \
    OMPI_F90=$LLVM_INSTALL_LOC/bin/${FLANG} \
    CXX=$LLVM_INSTALL_LOC/bin/clang++ \
    CC=$LLVM_INSTALL_LOC/bin/clang \
    FC=$LLVM_INSTALL_LOC/bin/${FLANG} \
    $_extra_configure_opts"

  if [[ "$_version" == "5.0.10" ]] ; then
    if [ -f "$thisdir/patches/ompi.patch" ] ; then
       runcmdin "patch --merge -p1" "$thisdir/patches/ompi.patch"
    fi
  fi

  runcmd "make -j${AOMP_JOB_THREADS}"
  runcmd "make install"
  if [ -L "$_linkfrom" ] ; then
    runcmd "rm $_linkfrom"
  fi
  runcmd "ln -sfr $_installdir $_linkfrom"
  echo "# $_linkfrom is now symbolic link to $_installdir " >>"$CMDLOGFILE"
}

################################################################################
# OpenMPI (standard build without ROCm support)
################################################################################
function buildopenmpi(){
  local _cname="openmpi"
  local _version=5.0.8
  _buildopenmpi_impl $_cname $_version
}

################################################################################
# ROCm OpenMPI - OpenMPI with ROCm/GPU-aware MPI support
# This builds OpenMPI with UCX, UCC, and ROCm support for GPU-aware MPI
################################################################################
function buildrocmopenmpi(){
  local _cname="rocmopenmpi"
  local _version=5.0.10
  local _installdir=$AOMP_SUPP_INSTALL/$_cname-$_version
  local _linkfrom=$AOMP_SUPP/$_cname
  local _builddir=$AOMP_SUPP_BUILD/$_cname

  if checkversion "$_cname" "$_version" "$_linkfrom"; then
    return
  fi

  derive_rocm_path || return
  echo "Info: Using ROCM_PATH=$ROCM_PATH"

  # Check and build dependencies if needed
  if [ ! -d "$AOMP_SUPP/ucx" ] ; then
    echo "Info: UCX not found at $AOMP_SUPP/ucx, building it first..."
    builducx
  fi
  UCX_PATH=$AOMP_SUPP/ucx

  if [ ! -d "$AOMP_SUPP/ucc" ] ; then
    echo "Info: UCC not found at $AOMP_SUPP/ucc, building it first..."
    builducc
  fi
  UCC_PATH=$AOMP_SUPP/ucc

  # Build OpenMPI with ROCm-specific configure options
  _buildopenmpi_impl $_cname $_version \
    "--with-rocm=$ROCM_PATH" \
    "--with-ucx=$UCX_PATH" \
    "--with-ucc=$UCC_PATH" \
    "--enable-mca-no-build=btl-uct" \
    "--enable-mpi" \
    "--enable-mpi-fortran" \
    "--disable-debug"

  # Configure default MCA parameters for UCX
  local _installdir=$AOMP_SUPP_INSTALL/rocmopenmpi-5.0.10
  if [ -d "$_installdir/etc" ] ; then
    echo "# Setting UCX as default point-to-point and one-sided communication"
    {
      echo "pml = ucx"
      echo "osc = ucx"
      echo "coll_ucc_enable = 1"
      echo "coll_ucc_priority = 100"
    } >> "${_installdir}/etc/openmpi-mca-params.conf"
    echo "# MCA params configured for UCX default" >>"$CMDLOGFILE"
  fi
}
function buildninja(){
  local _cname="ninja"
  local _version=1.13.2
  local _installdir=$AOMP_SUPP_INSTALL/$_cname-$_version
  local _linkfrom=$AOMP_SUPP/$_cname
  local _builddir=$AOMP_SUPP_BUILD/$_cname

  if checkversion "$_cname" "$_version" "$_linkfrom"; then
    return
  fi

  if [ -d "$_builddir" ] ; then
    runcmd "rm -rf $_builddir"
  fi
  runcmd "mkdir -p $_builddir"
  runcmd "cd $_builddir"
  runcmd "wget https://github.com/ninja-build/ninja/archive/refs/tags/v${_version}.tar.gz"
  runcmd "tar -xzf v${_version}.tar.gz"
  runcmd "cd ninja-$_version"
  _patch_file="$thisdir/patches/ninja-nprocs-v${_version}.patch"
  if [ -r "$_patch_file" ]; then
    runcmd   "cp $_patch_file $_builddir"
    runcmdin "patch --merge -p1" "$_patch_file"
  fi
  if [ -d "$_installdir" ] ; then
    runcmd "rm -rf $_installdir"
  fi
  runcmd "mkdir -p $_installdir/bin"
  runcmd "$AOMP_SUPP/cmake/bin/cmake -Bbuild-cmake"
  runcmd "$AOMP_SUPP/cmake/bin/cmake --build build-cmake"
  runcmd "cp -p build-cmake/ninja $_installdir/bin/."
  if [ -L "$_linkfrom" ] ; then
    runcmd "rm $_linkfrom"
  fi
  runcmd "ln -sfr $_installdir $_linkfrom"
  echo "# $_linkfrom is now symbolic link to $_installdir " >>"$CMDLOGFILE"
}

function getrocmpackage(){
  if [[ "$1" == "" || "$2" ==  "" || "$3" == "" ]]; then
    echo "ERROR: getrocmpackage requires 3 parameters - localname packagename componentversion"
    exit 1
  fi
  local _cname="$1"
  local _packagename="$2"
  local _componentversion="$3"
  local _directory
        _directory=$(echo "$2" | cut -b 1)
  local _version=10.2
  local _packageversion=10.2.0
  local _fullversion=100200
  local _buildnumber=2
  local _installdir=$AOMP_SUPP_INSTALL/$_cname-$_version
  local _linkfrom=$AOMP_SUPP/$_cname
  local _builddir=$AOMP_SUPP_BUILD/$_cname

  if checkversion "$_cname" "$_version" "$_linkfrom"; then
    return
  fi

  if [ -d "$_builddir" ] ; then
    runcmd "rm -rf $_builddir"
  fi
  runcmd "mkdir -p $_builddir"
  runcmd "cd $_builddir"
  osname=$(grep -e ^NAME= < /etc/os-release)
  if [[ $osname =~ "Ubuntu" ]]; then
    # not sure if deb_version is 20 or 22
    os_version=$(grep VERSION_ID /etc/os-release | cut -d"\"" -f2 | tr -d '.')
    # Currently unused as of ROCm 10.2.0
    #deb_version="24"
    #[ "$os_version" == "2204" ] && deb_version="22"
    runcmd "wget https://stable.repo.amd.com/rocm/core/packages/ubuntu$os_version/pool/main/${_packagename}${_version}_${_packageversion}-${_buildnumber}_amd64.deb"
    runcmd "dpkg -x ${_packagename}${_version}_${_packageversion}-${_buildnumber}_amd64.deb $_builddir"
  elif [[ $osname =~ "SLES" ]]; then
    runcmd "wget https://stable.repo.amd.com/rocm/core/packages/sles15/x86_64/$_packagename$_version-$_packageversion-$_buildnumber.x86_64.rpm"
    echo "$_packagename$_version-$_packageversion-$_buildnumber.x86_64.rpm | cpio -idm"
    rpm2cpio "$_packagename$_version-$_packageversion-$_buildnumber.x86_64.rpm" | cpio -idm
  else
    runcmd "wget https://stable.repo.amd.com/rocm/core/packages/rhel8/x86_64/$_packagename$_version-$_packageversion-$_buildnumber.x86_64.rpm"
    echo "$_packagename$_version-$_packageversion-$_buildnumber.x86_64.rpm | cpio -idm"
    rpm2cpio "$_packagename$_version-$_packageversion-$_buildnumber.x86_64.rpm" | cpio -idm
  fi

  if [ -d "$_installdir" ] ; then
    runcmd "rm -rf $_installdir"
  fi
  if [ "$_cname" == "rocm-core" ] ; then
    runcmd "mkdir -p $_installdir/lib"
    runcmd "mkdir -p $_installdir/include"
    runcmd "cp -rp $_builddir/opt/rocm/core-$_version/include/rocm-core $_installdir/include"
    runcmd "cp -rp $_builddir/opt/rocm/core-$_version/lib/librocm-core* $_installdir/lib"
    runcmd "cp -rp $_builddir/opt/rocm/core-$_version/.info $_installdir"
  elif [ "$_cname" == "aqlprofile" ] ; then
    runcmd "mkdir -p $_installdir/lib"
    runcmd "cd $_installdir"
    runcmd "cp -rp $_builddir/opt/rocm/core-$_version/lib/libhsa-amd-aqlprofile* $_installdir/lib"
  else
    runcmd "mkdir -p $_installdir/lib"
    runcmd "cd $_installdir"
    runcmd "cp -rp $_builddir/opt/rocm-$_packageversion/lib  $_installdir"
  fi

  if [ -L "$_linkfrom" ] ; then
    runcmd "rm $_linkfrom"
  fi
  runcmd "ln -sfr $_installdir $_linkfrom"
  echo "# $_linkfrom is now symbolic link to $_installdir " >>"$CMDLOGFILE"
}

function buildhdf5(){
  local variant=$1
  local _cname="hdf5$variant"
  local _version=2.2.0
  local _release=hdf5-2.2.0
  local _installdir=$AOMP_SUPP_INSTALL/$_cname-$_version
  local _linkfrom=$AOMP_SUPP/$_cname
  local _builddir=$AOMP_SUPP_BUILD/$_cname
  BUILD_TYPE=${BUILD_TYPE:-Release}

  declare -a MYVAROPTS
  MYVAROPTS=(-DCMAKE_CXX_COMPILER="$AOMP/bin/clang++"
             -DCMAKE_C_COMPILER="$AOMP/bin/clang"
             -DCMAKE_Fortran_COMPILER="$AOMP/bin/flang")

  if [ "$variant" == "-parallel" ]; then
      OPENMPI_INSTALL=${OPENMPI_INSTALL:-$AOMP_SUPP/rocmopenmpi}

      if [ ! -x "$OPENMPI_INSTALL/bin/mpicc" ] || [ ! -x "$OPENMPI_INSTALL/bin/mpifort" ]; then
        echo "ERROR: hdf5-parallel requires ROCm-aware OpenMPI at $OPENMPI_INSTALL"
        echo "       Build it first with: $0 rocmopenmpi"
        exit 1
      fi

      AOMP_CC=${AOMP_CC:-$(getaompcompiler amdclang clang)}
      AOMP_CXX=${AOMP_CXX:-$(getaompcompiler amdclang++ clang++)}
      AOMP_FC=${AOMP_FC:-$(getaompcompiler amdflang "$FLANG")}
      export OMPI_CC=${OMPI_CC:-$AOMP_CC}
      export OMPI_CXX=${OMPI_CXX:-$AOMP_CXX}
      export OMPI_FC=${OMPI_FC:-$AOMP_FC}

      MYVAROPTS=(-DCMAKE_CXX_COMPILER="$OPENMPI_INSTALL/bin/mpicxx"
                 -DCMAKE_C_COMPILER="$OPENMPI_INSTALL/bin/mpicc"
                 -DCMAKE_Fortran_COMPILER="$OPENMPI_INSTALL/bin/mpifort"
                 -DHDF5_ENABLE_PARALLEL=ON)
  fi

  declare -a MYCMAKEOPTS
  MYCMAKEOPTS=(-DCMAKE_BUILD_TYPE="$BUILD_TYPE"
             -DCMAKE_INSTALL_PREFIX="$_installdir"
             "${MYVAROPTS[@]}"
             -DHDF5_BUILD_FORTRAN=ON
             -DHDF5_BUILD_HL_LIB=ON
             -DHDF5_BUILD_TOOLS=ON
             -DBUILD_SHARED_LIBS=ON
             -DBUILD_STATIC_LIBS=ON
             -DHDF5_ENABLE_ZLIB_SUPPORT=ON
             -DHDF5_ENABLE_SZIP_SUPPORT=OFF
             -DHDF5_ENABLE_THREADSAFE=OFF
             -DBUILD_TESTING=OFF
             -DHDF5_INSTALL_MOD_FORTRAN=STATIC)

  if checkversion "$_cname" "$_version" "$_linkfrom"; then
    return
  fi

  if [ -d "$_builddir" ] ; then
    runcmd "rm -rf $_builddir"
  fi
  runcmd "mkdir -p $_builddir"
  runcmd "cd $_builddir"
  #runcmd " wget https://support.hdfgroup.org/ftp/HDF5/releases/$_release/hdf5-$_version/src/hdf5-$_version.tar.bz2"
  runcmd " wget https://github.com/HDFGroup/hdf5/releases/download/$_version/hdf5-$_version.tar.gz"
  runcmd "tar -xzf hdf5-$_version.tar.gz"
  runcmd "cd hdf5-$_version"
  if [ -d "$_installdir" ] ; then
    runcmd "rm -rf $_installdir"
  fi
  runcmd "mkdir -p $_installdir"
  runcmd "mkdir -p build"
  runcmd "cd build"
  #runcmd "./configure --enable-fortran --prefix=$_installdir"
  echo
  echo " -----Running cmake ---- "
  echo "${AOMP_CMAKE}" "$(shquot "${MYCMAKEOPTS[@]}")" \
       "../"

  if ! ${AOMP_CMAKE} "${MYCMAKEOPTS[@]}" ../; then
    echo "ERROR cmake failed. Cmake flags"
    echo "      $(shquot "${MYCMAKEOPTS[@]}")"
    exit 1
  fi
  runcmd "make -j${AOMP_JOB_THREADS}"
  runcmd "make install"
  if [ -L "$_linkfrom" ] ; then
    runcmd "rm $_linkfrom"
  fi
  runcmd "ln -sfr $_installdir $_linkfrom"
  echo "# $_linkfrom is now symbolic link to $_installdir " >>"$CMDLOGFILE"
}

function buildnetcdfc(){
  local _cname="netcdf-c"
  local _version=4.10.0
  local _installdir=$AOMP_SUPP_INSTALL/$_cname-$_version
  local _linkfrom=$AOMP_SUPP/$_cname
  local _builddir=$AOMP_SUPP_BUILD/$_cname
  BUILD_TYPE=${BUILD_TYPE:-Release}

  if checkversion "$_cname" "$_version" "$_linkfrom"; then
    return
  fi

  if [ ! -d "$AOMP_SUPP/hdf5" ] ; then
    echo "Info: HDF5 not found at $AOMP_SUPP/hdf5, building it first..."
    buildhdf5
  fi
  local _hdf5_path=$AOMP_SUPP/hdf5

  declare -a MYCMAKEOPTS
  MYCMAKEOPTS=(-DCMAKE_BUILD_TYPE="$BUILD_TYPE"
             -DCMAKE_INSTALL_PREFIX="$_installdir"
             -DCMAKE_INSTALL_LIBDIR=lib
             -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON
             -DCMAKE_C_COMPILER="$AOMP/bin/clang"
             -DCMAKE_PREFIX_PATH="$_hdf5_path"
             -DBUILD_SHARED_LIBS=ON
             -DNETCDF_ENABLE_HDF5=ON
             -DNETCDF_ENABLE_CDF5=ON
             -DNETCDF_ENABLE_DAP=OFF
             -DNETCDF_ENABLE_BYTERANGE=OFF
             -DNETCDF_ENABLE_S3=OFF
             -DNETCDF_ENABLE_NCZARR=OFF
             -DNETCDF_ENABLE_FILTER_SZIP=OFF
             -DNETCDF_BUILD_UTILITIES=ON
             -DNETCDF_ENABLE_EXAMPLES=OFF
             -DNETCDF_ENABLE_TESTS=OFF
             -DNETCDF_ENABLE_PARALLEL_TESTS=OFF)

  if [ -d "$_builddir" ] ; then
    runcmd "rm -rf $_builddir"
  fi
  runcmd "mkdir -p $_builddir"
  runcmd "cd $_builddir"
  runcmd "wget https://github.com/Unidata/netcdf-c/archive/refs/tags/v$_version.tar.gz"
  runcmd "tar -xzf v$_version.tar.gz"
  runcmd "cd netcdf-c-$_version"
  if [ -d "$_installdir" ] ; then
    runcmd "rm -rf $_installdir"
  fi
  runcmd "mkdir -p $_installdir"
  runcmd "mkdir -p build"
  runcmd "cd build"
  echo
  echo " -----Running cmake ---- "
  echo "${AOMP_CMAKE}" "$(shquot "${MYCMAKEOPTS[@]}")" \
       "../"

  if ! ${AOMP_CMAKE} "${MYCMAKEOPTS[@]}" ../; then
    echo "ERROR cmake failed. Cmake flags"
    echo "      $(shquot "${MYCMAKEOPTS[@]}")"
    exit 1
  fi
  runcmd "make -j${AOMP_JOB_THREADS}"
  runcmd "make install"
  if [ -L "$_linkfrom" ] ; then
    runcmd "rm $_linkfrom"
  fi
  runcmd "ln -sfr $_installdir $_linkfrom"
  echo "# $_linkfrom is now symbolic link to $_installdir " >>"$CMDLOGFILE"
}

function buildnetcdffortran(){
  local _cname="netcdf-fortran"
  local _version=4.6.2
  local _installdir=$AOMP_SUPP_INSTALL/$_cname-$_version
  local _linkfrom=$AOMP_SUPP/$_cname
  local _builddir=$AOMP_SUPP_BUILD/$_cname
  BUILD_TYPE=${BUILD_TYPE:-Release}

  if checkversion "$_cname" "$_version" "$_linkfrom"; then
    return
  fi

  if [ ! -d "$AOMP_SUPP/netcdf-c" ] ; then
    echo "Info: NetCDF-C not found at $AOMP_SUPP/netcdf-c, building it first..."
    buildnetcdfc
  fi
  local _netcdfc_path=$AOMP_SUPP/netcdf-c
  local _hdf5_path=$AOMP_SUPP/hdf5

  declare -a MYCMAKEOPTS
  MYCMAKEOPTS=(-DCMAKE_BUILD_TYPE="$BUILD_TYPE"
             -DCMAKE_INSTALL_PREFIX="$_installdir"
             -DCMAKE_INSTALL_LIBDIR=lib
             -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON
             -DCMAKE_C_COMPILER="$AOMP/bin/clang"
             -DCMAKE_Fortran_COMPILER="$AOMP/bin/flang"
             -DCMAKE_PREFIX_PATH="$_netcdfc_path;$_hdf5_path"
             -DBUILD_SHARED_LIBS=ON
             -DENABLE_TESTS=OFF
             -DBUILD_EXAMPLES=OFF)

  if [ -d "$_builddir" ] ; then
    runcmd "rm -rf $_builddir"
  fi
  runcmd "mkdir -p $_builddir"
  runcmd "cd $_builddir"
  runcmd "wget https://github.com/Unidata/netcdf-fortran/archive/refs/tags/v$_version.tar.gz"
  runcmd "tar -xzf v$_version.tar.gz"
  runcmd "cd netcdf-fortran-$_version"
  if [ -d "$_installdir" ] ; then
    runcmd "rm -rf $_installdir"
  fi
  runcmd "mkdir -p $_installdir"
  runcmd "mkdir -p build"
  runcmd "cd build"
  echo
  echo " -----Running cmake ---- "
  echo "${AOMP_CMAKE}" "$(shquot "${MYCMAKEOPTS[@]}")" \
       "../"

  if ! ${AOMP_CMAKE} "${MYCMAKEOPTS[@]}" ../; then
    echo "ERROR cmake failed. Cmake flags"
    echo "      $(shquot "${MYCMAKEOPTS[@]}")"
    exit 1
  fi
  runcmd "make -j${AOMP_JOB_THREADS}"
  runcmd "make install"
  if [ -L "$_linkfrom" ] ; then
    runcmd "rm $_linkfrom"
  fi
  runcmd "ln -sfr $_installdir $_linkfrom"
  echo "# $_linkfrom is now symbolic link to $_installdir " >>"$CMDLOGFILE"
}

function buildecbuild(){
  local _cname="ecbuild"
  local _version=develop
  local _installdir=$AOMP_SUPP_INSTALL/$_cname-$_version
  local _linkfrom=$AOMP_SUPP/$_cname
  local _builddir=$AOMP_SUPP_BUILD/$_cname

  if checkversion "$_cname" "$_version" "$_linkfrom"; then
    return
  fi

  declare -a MYCMAKEOPTS
  MYCMAKEOPTS=(-DCMAKE_INSTALL_PREFIX="$_installdir"
             -DENABLE_TESTS=OFF)

  if [ -d "$_builddir" ] ; then
    runcmd "rm -rf $_builddir"
  fi
  runcmd "mkdir -p $_builddir"
  runcmd "cd $_builddir"
  runcmd "git clone --branch $_version https://github.com/ecmwf/ecbuild.git ecbuild-$_version"
  runcmd "cd ecbuild-$_version"
  echo "# $_cname $_version is commit $(git rev-parse HEAD)" | tee -a "$CMDLOGFILE"
  if [ -d "$_installdir" ] ; then
    runcmd "rm -rf $_installdir"
  fi
  runcmd "mkdir -p $_installdir"
  runcmd "mkdir -p build"
  runcmd "cd build"
  echo
  echo " -----Running cmake ---- "
  echo "${AOMP_CMAKE}" "$(shquot "${MYCMAKEOPTS[@]}")" \
       "../"

  if ! ${AOMP_CMAKE} "${MYCMAKEOPTS[@]}" ../; then
    echo "ERROR cmake failed. Cmake flags"
    echo "      $(shquot "${MYCMAKEOPTS[@]}")"
    exit 1
  fi
  runcmd "make install"
  if [ -L "$_linkfrom" ] ; then
    runcmd "rm $_linkfrom"
  fi
  runcmd "ln -sfr $_installdir $_linkfrom"
  echo "# $_linkfrom is now symbolic link to $_installdir " >>"$CMDLOGFILE"
}

function buildfiat(){
  local variant=$1
  local _cname="fiat$variant"
  local _version=develop
  local _installdir=$AOMP_SUPP_INSTALL/$_cname-$_version
  local _linkfrom=$AOMP_SUPP/$_cname
  local _builddir=$AOMP_SUPP_BUILD/$_cname
  BUILD_TYPE=${BUILD_TYPE:-Release}

  if checkversion "$_cname" "$_version" "$_linkfrom"; then
    return
  fi

  if [ ! -d "$AOMP_SUPP/ecbuild" ] ; then
    echo "Info: ecbuild not found at $AOMP_SUPP/ecbuild, building it first..."
    buildecbuild
  fi
  local _ecbuild_path=$AOMP_SUPP/ecbuild

  declare -a MYVAROPTS
  MYVAROPTS=(-DCMAKE_C_COMPILER="$AOMP/bin/clang"
             -DCMAKE_Fortran_COMPILER="$AOMP/bin/flang"
             -DENABLE_MPI=OFF)

  # fiat-mpi: built against the ROCm-aware OpenMPI (needed by ecWAM)
  if [ "$variant" == "-mpi" ]; then
      OPENMPI_INSTALL=${OPENMPI_INSTALL:-$AOMP_SUPP/rocmopenmpi}

      if [ ! -x "$OPENMPI_INSTALL/bin/mpicc" ] || [ ! -x "$OPENMPI_INSTALL/bin/mpifort" ]; then
        echo "ERROR: fiat-mpi requires ROCm-aware OpenMPI at $OPENMPI_INSTALL"
        echo "       Build it first with: $0 rocmopenmpi"
        exit 1
      fi

      AOMP_CC=${AOMP_CC:-$(getaompcompiler amdclang clang)}
      AOMP_FC=${AOMP_FC:-$(getaompcompiler amdflang "$FLANG")}
      export OMPI_CC=${OMPI_CC:-$AOMP_CC}
      export OMPI_FC=${OMPI_FC:-$AOMP_FC}

      MYVAROPTS=(-DCMAKE_C_COMPILER="$AOMP_CC"
                 -DCMAKE_Fortran_COMPILER="$AOMP_FC"
                 -DMPI_C_COMPILER="$OPENMPI_INSTALL/bin/mpicc"
                 -DMPI_Fortran_COMPILER="$OPENMPI_INSTALL/bin/mpifort"
                 -DENABLE_MPI=ON)
  fi

  declare -a MYCMAKEOPTS
  MYCMAKEOPTS=(-DCMAKE_BUILD_TYPE="$BUILD_TYPE"
             -DCMAKE_INSTALL_PREFIX="$_installdir"
             -Decbuild_ROOT="$_ecbuild_path"
             "${MYVAROPTS[@]}"
             "-DCMAKE_C_FLAGS=-fopenmp -fPIC"
             "-DCMAKE_Fortran_FLAGS=-fopenmp -fPIC"
             -DENABLE_DR_HOOK_ROCTX=OFF
             -DENABLE_TESTS=OFF)

  if [ -d "$_builddir" ] ; then
    runcmd "rm -rf $_builddir"
  fi
  runcmd "mkdir -p $_builddir"
  runcmd "cd $_builddir"
  runcmd "git clone --branch $_version https://github.com/ecmwf-ifs/fiat.git fiat-$_version"
  runcmd "cd fiat-$_version"
  echo "# $_cname $_version is commit $(git rev-parse HEAD)" | tee -a "$CMDLOGFILE"
  if [ -d "$_installdir" ] ; then
    runcmd "rm -rf $_installdir"
  fi
  runcmd "mkdir -p $_installdir"
  runcmd "mkdir -p build"
  runcmd "cd build"
  echo
  echo " -----Running cmake ---- "
  echo "${AOMP_CMAKE}" "$(shquot "${MYCMAKEOPTS[@]}")" \
       "../"

  if ! ${AOMP_CMAKE} "${MYCMAKEOPTS[@]}" ../; then
    echo "ERROR cmake failed. Cmake flags"
    echo "      $(shquot "${MYCMAKEOPTS[@]}")"
    exit 1
  fi
  runcmd "make -j${AOMP_JOB_THREADS}"
  runcmd "make install"
  if [ -L "$_linkfrom" ] ; then
    runcmd "rm $_linkfrom"
  fi
  runcmd "ln -sfr $_installdir $_linkfrom"
  echo "# $_linkfrom is now symbolic link to $_installdir " >>"$CMDLOGFILE"
}

function buildeccodes(){
  local _cname="eccodes"
  local _version=2.44.0
  local _installdir=$AOMP_SUPP_INSTALL/$_cname-$_version
  local _linkfrom=$AOMP_SUPP/$_cname
  local _builddir=$AOMP_SUPP_BUILD/$_cname
  BUILD_TYPE=${BUILD_TYPE:-Release}

  if checkversion "$_cname" "$_version" "$_linkfrom"; then
    return
  fi

  if [ ! -d "$AOMP_SUPP/ecbuild" ] ; then
    echo "Info: ecbuild not found at $AOMP_SUPP/ecbuild, building it first..."
    buildecbuild
  fi
  local _ecbuild_path=$AOMP_SUPP/ecbuild

  # GRIB/BUFR library with C, C++ and Fortran interfaces (needed by ecWAM).
  declare -a MYCMAKEOPTS
  MYCMAKEOPTS=(-DCMAKE_BUILD_TYPE="$BUILD_TYPE"
             -DCMAKE_INSTALL_PREFIX="$_installdir"
             -Decbuild_ROOT="$_ecbuild_path"
             -DCMAKE_C_COMPILER="$AOMP/bin/clang"
             -DCMAKE_CXX_COMPILER="$AOMP/bin/clang++"
             -DCMAKE_Fortran_COMPILER="$AOMP/bin/flang"
             -DENABLE_FORTRAN=ON
             -DENABLE_MEMFS=ON
             -DENABLE_AEC=OFF
             -DENABLE_JPG=OFF
             -DENABLE_PNG=OFF
             -DENABLE_NETCDF=OFF
             -DENABLE_EXAMPLES=OFF
             -DENABLE_TESTS=OFF)

  if [ -d "$_builddir" ] ; then
    runcmd "rm -rf $_builddir"
  fi
  runcmd "mkdir -p $_builddir"
  runcmd "cd $_builddir"
  runcmd "git clone --depth 1 --branch $_version https://github.com/ecmwf/eccodes.git eccodes-$_version"
  runcmd "cd eccodes-$_version"
  if [ -d "$_installdir" ] ; then
    runcmd "rm -rf $_installdir"
  fi
  runcmd "mkdir -p $_installdir"
  runcmd "mkdir -p build"
  runcmd "cd build"
  echo
  echo " -----Running cmake ---- "
  echo "${AOMP_CMAKE}" "$(shquot "${MYCMAKEOPTS[@]}")" \
       "../"

  if ! ${AOMP_CMAKE} "${MYCMAKEOPTS[@]}" ../; then
    echo "ERROR cmake failed. Cmake flags"
    echo "      $(shquot "${MYCMAKEOPTS[@]}")"
    exit 1
  fi
  runcmd "make -j${AOMP_JOB_THREADS}"
  runcmd "make install"
  if [ -L "$_linkfrom" ] ; then
    runcmd "rm $_linkfrom"
  fi
  runcmd "ln -sfr $_installdir $_linkfrom"
  echo "# $_linkfrom is now symbolic link to $_installdir " >>"$CMDLOGFILE"
}

function buildlapack(){
  local _cname="lapack"
  local _version=3.12.1
  local _installdir=$AOMP_SUPP_INSTALL/$_cname-$_version
  local _linkfrom=$AOMP_SUPP/$_cname
  local _builddir=$AOMP_SUPP_BUILD/$_cname
  BUILD_TYPE=${BUILD_TYPE:-Release}

  if checkversion "$_cname" "$_version" "$_linkfrom"; then
    return
  fi

  declare -a MYCMAKEOPTS
  MYCMAKEOPTS=(-DCMAKE_BUILD_TYPE="$BUILD_TYPE"
             -DCMAKE_INSTALL_PREFIX="$_installdir"
             -DCMAKE_INSTALL_LIBDIR=lib
             -DCMAKE_C_COMPILER="$AOMP/bin/clang"
             -DCMAKE_Fortran_COMPILER="$AOMP/bin/flang"
             -DCMAKE_POSITION_INDEPENDENT_CODE=ON
             -DBUILD_SHARED_LIBS=OFF
             -DBUILD_TESTING=OFF)

  if [ -d "$_builddir" ] ; then
    runcmd "rm -rf $_builddir"
  fi
  runcmd "mkdir -p $_builddir"
  runcmd "cd $_builddir"
  runcmd "wget https://github.com/Reference-LAPACK/lapack/archive/refs/tags/v$_version.tar.gz"
  runcmd "tar -xzf v$_version.tar.gz"
  runcmd "cd lapack-$_version"
  if [ -d "$_installdir" ] ; then
    runcmd "rm -rf $_installdir"
  fi
  runcmd "mkdir -p $_installdir"
  runcmd "mkdir -p build"
  runcmd "cd build"
  echo
  echo " -----Running cmake ---- "
  echo "${AOMP_CMAKE}" "$(shquot "${MYCMAKEOPTS[@]}")" \
       "../"

  if ! ${AOMP_CMAKE} "${MYCMAKEOPTS[@]}" ../; then
    echo "ERROR cmake failed. Cmake flags"
    echo "      $(shquot "${MYCMAKEOPTS[@]}")"
    exit 1
  fi
  runcmd "make -j${AOMP_JOB_THREADS}"
  runcmd "make install"
  if [ -L "$_linkfrom" ] ; then
    runcmd "rm $_linkfrom"
  fi
  runcmd "ln -sfr $_installdir $_linkfrom"
  echo "# $_linkfrom is now symbolic link to $_installdir " >>"$CMDLOGFILE"
}

function buildsilo(){
  local _cname="silo"
  local _version=4.11.1
  local _installdir=$AOMP_SUPP_INSTALL/silo-$_version
  local _linkfrom=$AOMP_SUPP/silo
  local _builddir=$AOMP_SUPP_BUILD/silo

  if checkversion "$_cname" "$_version" "$_linkfrom"; then
    return
  fi

  if [ -d "$_builddir" ] ; then
    runcmd "rm -rf $_builddir"
  fi
  runcmd "mkdir -p $_builddir"
  runcmd "cd $_builddir"
  runcmd "wget https://github.com/LLNL/Silo/releases/download/$_version/silo-$_version.tar.xz"
  runcmd "tar -x --xz -f silo-$_version.tar.xz"
  runcmd "cd silo-$_version"
  if [ -d "$_installdir" ] ; then
    runcmd "rm -rf $_installdir"
  fi
  runcmd "mkdir -p $_installdir"
  runcmd "./configure --prefix=$_installdir"
  runcmd "make -j${AOMP_JOB_THREADS}"
  runcmd "make install"
  if [ -L "$_linkfrom" ] ; then
    runcmd "rm $_linkfrom"
  fi
  runcmd "ln -sfr $_installdir $_linkfrom"
  echo "# $_linkfrom is now symbolic link to $_installdir " >>"$CMDLOGFILE"
}

function buildfftw(){
  local _cname="fftw"
  local _version=3.3.8
  local _installdir=$AOMP_SUPP_INSTALL/fftw-$_version
  local _linkfrom=$AOMP_SUPP/fftw
  local _builddir=$AOMP_SUPP_BUILD/fftw

  if checkversion "$_cname" "$_version" "$_linkfrom"; then
    return
  fi

  if [ -d "$_builddir" ] ; then
    runcmd "rm -rf $_builddir"
  fi
  runcmd "mkdir -p $_builddir"
  runcmd "cd $_builddir"
  runcmd "wget http://www.fftw.org/fftw-$_version.tar.gz"
  runcmd "tar -xzf fftw-$_version.tar.gz"
  runcmd "cd fftw-$_version"
  if [ -d "$_installdir" ] ; then
    runcmd "rm -rf $_installdir"
  fi
  runcmd "mkdir -p $_installdir"
  runcmd "./configure --prefix=$_installdir --enable-shared --enable-threads --enable-sse2 --enable-avx"
  runcmd "make -j${AOMP_JOB_THREADS}"
  runcmd "make install"
  runcmd "make clean"
  runcmd "./configure --prefix=$_installdir --enable-shared --enable-threads --enable-sse2 --enable-avx --enable-float"
  runcmd "make -j${AOMP_JOB_THREADS}"
  runcmd "make install"
  if [ -L "$_linkfrom" ] ; then
    runcmd "rm $_linkfrom"
  fi
  runcmd "ln -sfr $_installdir $_linkfrom"
  echo "# $_linkfrom is now symbolic link to $_installdir " >>"$CMDLOGFILE"
}


function buildcmake(){
  local _cname="cmake"
  local _version=3.31.0
  local _installdir=$AOMP_SUPP_INSTALL/$_cname-$_version
  local _linkfrom=$AOMP_SUPP/$_cname
  local _builddir=$AOMP_SUPP_BUILD/$_cname

  if checkversion "$_cname" "$_version" "$_linkfrom"; then
    return
  fi

  if [ -d "$_builddir" ] ; then
    runcmd "rm -rf $_builddir"
  fi
  runcmd "mkdir -p $_builddir"
  runcmd "cd $_builddir"
  runcmd "wget https://github.com/Kitware/CMake/releases/download/v$_version/cmake-$_version.tar.gz"
  runcmd "tar -xzf cmake-$_version.tar.gz"
  runcmd "cd cmake-$_version"
  if [ -d "$_installdir" ] ; then
    runcmd "rm -rf $_installdir"
  fi
  runcmd "mkdir -p $_installdir"
  runcmd "./bootstrap --parallel=8 --prefix=$_installdir"
  runcmd "make -j${AOMP_JOB_THREADS}"
  runcmd "make install"
  if [ -L "$_linkfrom" ] ; then
    runcmd "rm $_linkfrom"
  fi
  runcmd "ln -sfr $_installdir $_linkfrom"
  echo "# $_linkfrom is now symbolic link to $_installdir " >>"$CMDLOGFILE"
}

function buildrocmsmilib(){
  local _cname="rocmsmilib"
  local _version=10.2
  local _installdir=$AOMP_SUPP_INSTALL/rocmsmilib-$_version
  local _linkfrom=$AOMP_SUPP/rocmsmilib
  local _builddir=$AOMP_SUPP_BUILD/rocmsmilib

  if checkversion "$_cname" "$_version" "$_linkfrom"; then
    return
  fi

  if [ -d "$_builddir" ] ; then
    runcmd "rm -rf $_builddir"
  fi
  runcmd "mkdir -p $_builddir"
  runcmd "cd $_builddir"
  runcmd "wget https://github.com/ROCm/rocm-systems/releases/download/therock-10.2/rocm-smi-lib.tar.gz"
  runcmd "tar xf rocm-smi-lib.tar.gz"
  runcmd "mv rocm-smi-lib rocm-smi-lib-$_version"
  runcmd "cd rocm-smi-lib-$_version"

  # Patch rocm_smi/CMakeLists.txt to add DRM_INCLUDE_DIRS to SMI_EXAMPLE_EXE. TheRock does not need this because they
  # have a global include_directories() before rocm_smi is built. runcmd does not like the variables and expands them.
  # Just run without the check for now.
  # TODO: rocmsmi will be deprecated in 10.1
  grep -Fq 'target_include_directories(${SMI_EXAMPLE_EXE} PRIVATE ${DRM_INCLUDE_DIRS})' rocm_smi/CMakeLists.txt || \
  sed -i '/target_link_libraries(${SMI_EXAMPLE_EXE} ${ROCM_SMI_TARGET})/a target_include_directories(${SMI_EXAMPLE_EXE} PRIVATE ${DRM_INCLUDE_DIRS})' rocm_smi/CMakeLists.txt

  runcmd "mkdir -p build"
  runcmd "cd build"
  runcmd "$AOMP_SUPP/cmake/bin/cmake -DCMAKE_INSTALL_PREFIX=$_installdir -DCMAKE_PREFIX_PATH=$ROCM_SYSDEPS_PATH .."
  if [ -d "$_installdir" ] ; then
    runcmd "rm -rf $_installdir"
  fi
  runcmd "mkdir -p $_installdir"
  runcmd "make -j${AOMP_JOB_THREADS}"
  runcmd "make install"
  if [ -L "$_linkfrom" ] ; then
    runcmd "rm $_linkfrom"
  fi
  runcmd "ln -sfr $_installdir $_linkfrom"
  echo "# $_linkfrom is now symbolic link to $_installdir " >>"$CMDLOGFILE"
}

function buildhwloc(){
  local _cname="hwloc"
  local _version=2.7
  local _installdir=$AOMP_SUPP_INSTALL/hwloc-$_version
  local _linkfrom=$AOMP_SUPP/hwloc
  local _builddir=$AOMP_SUPP_BUILD/hwloc

  if checkversion "$_cname" "$_version" "$_linkfrom"; then
    return
  fi

  if [ ! -d "$AOMP_SUPP/rocmsmilib/lib" ] && [ ! -d "$AOMP_SUPP/rocmsmilib/lib64" ]; then
    echo "ERROR: Must build rocmsmilib before hwloc. Try:"
    echo "       $0 rocmsmilib"
    echo "#ERROR: You must build rocmsmilib before hwloc because static build of hwloc depends on rocsmilib">>"$CMDLOGFILE"
    exit 1
  fi
  if [ -d "$_builddir" ] ; then
    runcmd "rm -rf $_builddir"
  fi
  runcmd "mkdir -p $_builddir"
  runcmd "cd $_builddir"
  runcmd "git clone https://github.com/open-mpi/hwloc hwloc-$_version"
  runcmd "cd hwloc-$_version"
  runcmd "git checkout v$_version"
  runcmd "./autogen.sh"
  runcmd "./configure --prefix=$_installdir --with-pic=yes --enable-static=yes --enable-shared=no --disable-io --disable-libudev --disable-libxml2 --with-rocm=$AOMP_SUPP/rocsmilib"
  if [ -d "$_installdir" ] ; then
    runcmd "rm -rf $_installdir"
  fi
  runcmd "mkdir -p $_installdir"
  runcmd "make -j${AOMP_JOB_THREADS}"
  runcmd "make install"
  if [ -L "$_linkfrom" ] ; then
    runcmd "rm $_linkfrom"
  fi
  runcmd "ln -sfr $_installdir $_linkfrom"
  echo "# $_linkfrom is now symbolic link to $_installdir " >>"$CMDLOGFILE"
}

#---------------------------   Main script starts here -----------------------
sname=${0##*/}
CMDLOGFILE=$AOMP_SUPP_BUILD/cmdlog
mkdir -p "$AOMP_SUPP_BUILD"
if [ "$1" == "-h" ] ; then
  build_supp_help
  exit 0
fi
if [ "$1" == "install" ] ; then
  # build_aomp.sh will try to install each aomp component including "prereq"
  # but they are already installed so we just return here to avoid error message.
  # when building aomp from scratch.
  exit 0
fi
if [ "$1" == "" ] ; then
  if [ "$sname" == "build_prereq.sh" ] ; then
    _components="$PREREQUISITE_COMPONENTS"
  else
    _components="$SUPPLEMENTAL_COMPONENTS"
  fi
else
  _components=$*
fi
# save the current directory
curdir=$PWD
for _component in $_components ; do
  _thisdate=$(date)
  {
    echo ""
    echo "# -------------------------------------------------"
    echo "# $_component build started on $_thisdate"
  } >> "$CMDLOGFILE"
  if [ "$_component" == "openmpi" ] ; then
    buildopenmpi
  elif [ "$_component" == "rocmopenmpi" ] ; then
    buildrocmopenmpi
  elif [ "$_component" == "xpmem" ] ; then
    buildxpmem
  elif [ "$_component" == "ucx" ] ; then
    builducx
  elif [ "$_component" == "ucc" ] ; then
    builducc
  elif [ "$_component" == "silo" ] ; then
    buildsilo
  elif [ "$_component" == "hdf5" ] ; then
    buildhdf5
  elif [ "$_component" == "hdf5-parallel" ] ; then
    buildhdf5 "-parallel"
  elif [ "$_component" == "netcdf-c" ] ; then
    buildnetcdfc
  elif [ "$_component" == "netcdf-fortran" ] ; then
    buildnetcdffortran
  elif [ "$_component" == "ecbuild" ] ; then
    buildecbuild
  elif [ "$_component" == "fiat" ] ; then
    buildfiat
  elif [ "$_component" == "fiat-mpi" ] ; then
    buildfiat "-mpi"
  elif [ "$_component" == "eccodes" ] ; then
    buildeccodes
  elif [ "$_component" == "lapack" ] ; then
    buildlapack
  elif [ "$_component" == "fftw" ] ; then
    buildfftw
  elif [ "$_component" == "hwloc" ] ; then
    buildhwloc
  elif [ "$_component" == "cmake" ] ; then
    buildcmake
  elif [ "$_component" == "rocmsmilib" ] ; then
    buildrocmsmilib
  elif [ "$_component" == "ninja" ] ; then
    buildninja
  elif [ "$_component" == "aqlprofile" ] ; then
    getrocmpackage aqlprofile amdrocm-profiler-base 10.2.0
  elif [ "$_component" == "openclicdloader" ] ; then
    getrocmpackage openclicdloader rocm-opencl-icd-loader 1.2
  elif [ "$_component" == "rocm-core" ] ; then
    getrocmpackage rocm-core amdrocm-base 10.2.0
  else
    echo "ERROR:  Invalid component name $_component" >>"$CMDLOGFILE"
    echo "ERROR:  Invalid component name $_component"
    if [ "$sname" == "build_prereq.sh" ] ; then
       echo "        Must be a subset of: $PREREQUISITE_COMPONENTS"
    else
       echo "        Must be a subset of: $SUPPLEMENTAL_COMPONENTS"
    fi
    exit 0
  fi
  _thisdate=$(date)
  echo "# DONE: successful build of $_component on $_thisdate " >>"$CMDLOGFILE"
done

cd "$curdir" || exit
