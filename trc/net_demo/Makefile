BASE_DIR=$(realpath ../..)
APP:=net_runner
MSLIB:=mindspore-lite
MSDIR:=$(BASE_DIR)/mindspore/lite/build/src

SRC:=net_runner.cc  dataset.cc
OBJ:=$(SRC:.cc=.o)





CFLAGS := -g -Ofast -std=c++17  \
	-I $(BASE_DIR)/mindspore/lite \
	-I $(BASE_DIR)/mindspore/lite/build \
	-I $(BASE_DIR)/mindspore/core \
	-I $(BASE_DIR)/third_party/flatbuffers/include \
	-I $(BASE_DIR)/third_party/securec/include  \
	-I $(BASE_DIR)/graphengine/third_party/fwkacllib/inc


ifeq ($(TARGET),rpi4)
CXX := aarch64-linux-gnu-g++-10
LD :=  aarch64-linux-gnu-ld
#LDFLAGS = $(BASE_DIR)/mindspore/lite/build//src/libmindspore-lite.a -pthread
LDFLAGS := -L$(MSDIR) -l$(MSLIB) -ldl -pthread -Wl,-rpath,$(MSDIR)/
else
LDFLAGS := -L$(MSDIR) -l$(MSLIB) -lpthread -Wl,-rpath,$(MSDIR)
endif  


  

#LDFLAGS += ../build/mindspore/_deps/protobuf-src/_build/libprotobuf.a
#LDFLAGS += ../third_party/protobuf/src/.libs/libprotobuf.a

all:$(APP)

$(APP): $(OBJ) $(MSDIR)/lib$(MSLIB).so
	$(CXX)  $(OBJ) $(LDFLAGS) -o $@

clean:
	rm *.o $(APP)


%.o:%.cc
	$(CXX) $(CFLAGS) -c $< -o $@
