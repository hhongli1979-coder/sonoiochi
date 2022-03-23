BASE_DIR=$(realpath ../..)
APP:=net_runner
LITELIB=mindspore-lite
TRAINLIB:=mindspore-lite-train
MSDIR:=$(BASE_DIR)/mindspore/lite/build/src
MDDIR:=$(BASE_DIR)/mindspore/lite/build/minddata
JPEG:=$(BASE_DIR)/mindspore/lite/test/do_test


SRC:=net_runner.cc  dataset.cc
OBJ:=$(SRC:.cc=.o)





CFLAGS := -g -O0 -std=c++17  \
	-I $(BASE_DIR)/mindspore/lite \
	-I $(BASE_DIR)/mindspore/lite/build \
	-I $(BASE_DIR)/mindspore/ccsrc/backend/kernel_compiler/cpu \
	-I $(BASE_DIR)/mindspore/core \
	-I $(BASE_DIR)/mindspore/core/mindrt/src \
	-I $(BASE_DIR)/mindspore/lite/build/_deps/flatbuffers-src/include \
	-I $(BASE_DIR)/third_party/securec/include  \
	-I $(BASE_DIR)/graphengine/third_party/fwkacllib/inc \
	-I $(BASE_DIR) \


ifeq ($(TARGET),rpi4)
CXX := aarch64-linux-gnu-g++-10
LD :=  aarch64-linux-gnu-ld
LDFLAGS := -L$(MSDIR) -l$(LITELIB) -l$(TRAINLIB) -ldl -pthread -Wl,-rpath,$(MSDIR)/
else
LDFLAGS := -L$(JPEG) -L$(MDDIR) -L$(MSDIR) -l$(LITELIB) -l$(TRAINLIB) -lpthread \
-Wl,-rpath,$(MSDIR) -Wl,-rpath,$(MDDIR) -Wl,-rpath,$(JPEG)
endif  

all:$(APP)

$(APP): $(OBJ)
	$(CXX)  $(OBJ) $(LDFLAGS) -o $@

clean:
	rm *.o $(APP)


%.o:%.cc
	$(CXX) $(CFLAGS) -c $< -o $@
