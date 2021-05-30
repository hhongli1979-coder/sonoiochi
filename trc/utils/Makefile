BASE_DIR=$(realpath ../..)
APP:=testTuning
SO:=libtuning_model.so
MSLIB:=mindspore-lite
MSDIR:=$(BASE_DIR)/mindspore/lite/build/src

SRC:=tuningUtils.cpp
OBJ:=$(SRC:.cpp=.o)

CFLAGS := -g -fPIC -Ofast -std=c++17  \
	-I $(BASE_DIR)/mindspore/lite \
	-I $(BASE_DIR)/mindspore/lite/build \
	-I $(BASE_DIR)/mindspore/core \
	-I $(BASE_DIR)/third_party/flatbuffers/include \
	-I $(BASE_DIR)/third_party/securec/include  \
	-I $(BASE_DIR)/graphengine/third_party/fwkacllib/inc




LDFLAGS := -L$(MSDIR) -l$(MSLIB) -lpthread -Wl,-rpath,$(MSDIR)
  

#LDFLAGS += ../build/mindspore/_deps/protobuf-src/_build/libprotobuf.a
#LDFLAGS += ../third_party/protobuf/src/.libs/libprotobuf.a

all:$(APP) 

$(APP): testTuning.o $(SO)
	$(CXX) $(CFLAGS) $(OBJ) $(LDFLAGS) testTuning.o -o $@

$(SO): $(OBJ) 
	$(CXX) -shared $^ -o $@

clean:
	rm -f *.o $(APP) $(SO) *.ms


%.o:%.cpp 
	$(CXX) $(CFLAGS) -c $< -o $@
