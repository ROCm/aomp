NOOPT        = 1
include ../../Makefile.defs

TESTNAME     = lcompiler-2309
TESTSRC_MAIN = lcompiler-2309.f90
TESTSRC_AUX  =
TESTSRC_ALL  = $(TESTSRC_MAIN) $(TESTSRC_AUX)

FLANG        ?= flang
OMP_BIN      = $(AOMP)/bin/$(FLANG)
CC           = $(OMP_BIN) $(VERBOSE)
OMP_FLAGS   += $(FLANG_GPU_LINK_FLAGS)
#-ccc-print-phases
#"-\#\#\#"

include ../Makefile.rules
