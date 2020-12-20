APP:=readir

SRC:=readir.cc ../mindspore/lite/build/proto/mind_ir.pb.cc
OBJ:=$(SRC:.cc=.o)

CFLAGS = -g

CFLAGS += -I ../mindspore/lite  \
-I ../third_party/protobuf/src -I ../mindspore/lite/build/_deps/protobuf-src/src/

LDFLAGS += ../mindspore/lite/build/_deps/protobuf-src/_build/libprotobuf.a

all:$(APP)

$(APP): $(OBJ)
	$(CXX)  $(OBJ) $(LDFLAGS) -o $@

clean:
	rm *.o $(APP)


%.o:%.cc
	$(CXX) $(CFLAGS) -c $< -o $@
