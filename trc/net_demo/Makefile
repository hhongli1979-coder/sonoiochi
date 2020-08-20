APP:=net_runner

BASE_DIR=$(realpath ../..)


SRC:=net_runner.cc 
OBJ:=$(SRC:.cc=.o)

CFLAGS := -g -std=c++17  \
	-I $(BASE_DIR)/mindspore/lite \
	-I $(BASE_DIR)/mindspore/core \
	-I $(BASE_DIR)/third_party/flatbuffers/include \
	-I $(BASE_DIR)/third_party/securec/include  \
	-I $(BASE_DIR)/graphengine/third_party/fwkacllib/inc



LDFLAGS := -L$(BASE_DIR)/mindspore/lite/build/src/ -lmindspore-lite -lpthread -Wl,-rpath,$(BASE_DIR)/mindspore/lite/build/src/
  

#LDFLAGS += ../build/mindspore/_deps/protobuf-src/_build/libprotobuf.a
#LDFLAGS += ../third_party/protobuf/src/.libs/libprotobuf.a

all:$(APP)

$(APP): $(OBJ)
	$(CXX)  $(OBJ) $(LDFLAGS) -o $@

clean:
	rm *.o $(APP)


%.o:%.cc
	$(CXX) $(CFLAGS) -c $< -o $@