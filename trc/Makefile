APP:=readpb

SRC:=readonnx.cc ../mindspore/lite/tools/converter/parser/onnx/onnx.pb.cc 
OBJ:=$(SRC:.cc=.o)

CFLAGS = -g

CFLAGS += -I ../mindspore/lite  \
-I ../third_party/protobuf/src

#LDFLAGS += ../build/mindspore/_deps/protobuf-src/_build/libprotobuf.a
LDFLAGS += ../third_party/protobuf/src/.libs/libprotobuf.a

all:$(APP)

$(APP): $(OBJ)
	$(CXX)  $(OBJ) $(LDFLAGS) -o $@

clean:
	rm *.o $(APP)


%.o:%.cc
	$(CXX) $(CFLAGS) -c $< -o $@
