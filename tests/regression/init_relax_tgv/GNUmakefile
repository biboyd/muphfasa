# GNUmakefile for the iterative-initialization TGV regression test
# (tests/regression/init_relax_tgv/). Builds test_init_relax_tgv directly, without
# going through CMake.
#
# Usage:
#   make                    # build test_init_relax_tgv (2-D, no MPI, by default)
#   ./test_init_relax_tgv2d.gnu.ex inputs
#
# The InitData.cpp in this directory (velocity-only Taylor-Green start, rho = 1)
# shadows src/Simulation/InitData.cpp: Make.rules searches the current directory
# before any VPATH_LOCATIONS entry. It includes ../tgv2d/TgvAnalytic.H relative
# to its own location, so no copy of the analytic solution is needed.

TOP := ../../..

DIM ?= 2

EBASE = test_init_relax_tgv

CEXE_sources += main.cpp

include $(TOP)/Make.muphfasa
