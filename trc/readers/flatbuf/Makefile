BASE:=$(shell git rev-parse --show-toplevel)
APP:=readfb 

SRC:=readfb.cc graph.cc topological.cc inner_allocator.cc
OBJ:=$(SRC:.cc=.o)

CFLAGS = -g -std=c++17

CFLAGS += -I $(BASE)/mindspore/lite  \
          -I $(BASE)/mindspore/lite/build \
          -I $(BASE)/mindspore/lite/build/_deps/flatbuffers-src/include/ \
          -I $(BASE)/mindspore \
		  -I $(BASE)/mindspore/core

LDFLAGS += $(BASE)/mindspore/lite/build/_deps/flatbuffers-src/_build/libflatbuffers.a

all:$(APP)

$(APP): $(OBJ)
	$(CXX)  $(OBJ) $(LDFLAGS) -o $@

clean:
	rm *.o $(APP)


%.o:%.cc
	$(CXX) $(CFLAGS) -c $< -o $@
