CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17
SDL_CFLAGS := $(shell sdl2-config --cflags)
SDL_LIBS := $(shell sdl2-config --libs)
TARGET := ../../bin/projectm_pipe

all: $(TARGET)

$(TARGET): main.cpp
	mkdir -p $(dir $(TARGET))
	$(CXX) $(CXXFLAGS) main.cpp -o $(TARGET) $(SDL_CFLAGS) -I/usr/include/libprojectM $(SDL_LIBS) -lprojectM -lGL -lm

clean:
	rm -f $(TARGET)

.PHONY: all clean
