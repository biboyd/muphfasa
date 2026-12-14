# GNUmakefile for the EB pipe iterative-initialization regression test
# (tests/regression/init_relax_pipe/). Needs embedded boundaries (USE_EB=TRUE)
# and is 3-D.
#
# Usage:
#   make DIM=3                # test_init_relax_pipe3d.gnu.ex
#   ./test_init_relax_pipe3d.gnu.ex inputs3d
#
# The pipe geometry is the pipe_poiseuille one: its EBFunc.cpp is found through
# VPATH_LOCATIONS (the sibling directory) ahead of src/Geometry/EBFunc.cpp, same
# mechanism as the local InitData.cpp, which shadows the default quiescent start.

TOP := ../../..

DIM ?= 3

USE_EB = TRUE

EBASE = test_init_relax_pipe

VPATH_LOCATIONS += ../pipe_poiseuille

CEXE_sources += main.cpp

include $(TOP)/Make.muphfasa
