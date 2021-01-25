BASE:=$(shell git rev-parse --show-toplevel)
APP:=readir

SRC:=readir.cc $(BASE)/mindspore/lite/build/proto/mind_ir.pb.cc
OBJ:=$(SRC:.cc=.o)

CFLAGS = -g

CFLAGS += -I $(BASE)/mindspore/lite  \
          -I $(BASE)/third_party/protobuf/src \
		  -I $(BASE)/mindspore/lite/build/_deps/protobuf-src/src/

LDFLAGS += $(BASE)/mindspore/lite/build/_deps/protobuf-src/_build/libprotobuf.a

all:$(APP)

$(APP): $(OBJ)
	$(CXX)  $(OBJ) $(LDFLAGS) -o $@

clean:
	rm *.o $(APP)


%.o:%.cc
	$(CXX) $(CFLAGS) -c $< -o $@
