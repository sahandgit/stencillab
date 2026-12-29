CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -fopenmp -Wall -Wextra -fPIC
.PHONY: build test benchmark clean
build: stencillab/libstencil.so
stencillab/libstencil.so: src/solver.cpp
	$(CXX) $(CXXFLAGS) -shared $< -o $@
test: build
	python -m unittest discover -s tests -v
benchmark: build
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg python -m stencillab --output results
clean:
	rm -f stencillab/libstencil.so
