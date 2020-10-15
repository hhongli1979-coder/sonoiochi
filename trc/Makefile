APP:=readpb

SRC:=readonnx.cc ../mindspore/lite/build/proto/onnx.pb.cc
OBJ:=$(SRC:.cc=.o)

CFLAGS = -g

CFLAGS += -I ../mindspore/lite  \
-I ../third_party/protobuf/src -I ../mindspore/lite/build/_deps/protobuf-src/src/

#LDFLAGS += ../build/mindspore/_deps/protobuf-src/_build/libprotobuf.a
LDFLAGS += ../mindspore/lite/build/_deps/protobuf-src/_build/libprotobuf.a

all:$(APP)

$(APP): $(OBJ)
	$(CXX)  $(OBJ) $(LDFLAGS) -o $@

clean:
	rm *.o $(APP)


%.o:%.cc
	$(CXX) $(CFLAGS) -c $< -o $@
