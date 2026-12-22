CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra
all: phase.so
phase.so: phase.cpp
	$(CXX) $(CXXFLAGS) -fPIC -shared $< -o $@
