BASE_DIR=$(realpath ../..)
APP:=net_runner
MSLIB:=mindspore-lite-train
MSDIR:=$(BASE_DIR)/mindspore/lite/build/src

SRC:=net_runner.cc  dataset.cc
OBJ:=$(SRC:.cc=.o)





CFLAGS := -g -O0 -std=c++17  \
	-I $(BASE_DIR)/mindspore/lite \
	-I $(BASE_DIR)/mindspore/lite/build \
	-I $(BASE_DIR)/mindspore/ccsrc/backend/kernel_compiler/cpu \
	-I $(BASE_DIR)/mindspore/core \
	-I $(BASE_DIR)/third_party/flatbuffers/include \
	-I $(BASE_DIR)/third_party/securec/include  \
	-I $(BASE_DIR)/graphengine/third_party/fwkacllib/inc \
	-I $(BASE_DIR) \


ifeq ($(TARGET),rpi4)
CXX := aarch64-linux-gnu-g++-10
LD :=  aarch64-linux-gnu-ld
LDFLAGS := -L$(MSDIR) -l$(MSLIB) -ldl -pthread -Wl,-rpath,$(MSDIR)/
else
LDFLAGS := -L$(MSDIR) -l$(MSLIB) -lpthread -Wl,-rpath,$(MSDIR)
endif  

all:$(APP)

$(APP): $(OBJ) $(MSDIR)/lib$(MSLIB).so
	$(CXX)  $(OBJ) $(LDFLAGS) -o $@

clean:
	rm *.o $(APP)


%.o:%.cc
	$(CXX) $(CFLAGS) -c $< -o $@
