include ../../Makefile.defs

HSA_XNACK ?= 1

TESTNAME     = implicit_maps
TESTSRC_MAIN = implicit_maps.cpp
TESTSRC_AUX  =
TESTSRC_ALL  = $(TESTSRC_MAIN) $(TESTSRC_AUX)
RUNENV       += HSA_XNACK=${HSA_XNACK}

CLANG        ?= clang++
OMP_BIN      = $(AOMP)/bin/$(CLANG)
CC           = $(OMP_BIN) $(VERBOSE)
#-ccc-print-phases
#"-\#\#\#"

include ../Makefile.rules
