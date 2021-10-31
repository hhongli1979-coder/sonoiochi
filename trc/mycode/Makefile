BASE_DIR=$(shell git rev-parse --show-toplevel)
APP:=lenet

SRC:=cfg.cpp Lenet.cpp node.cpp ops.cpp expr.cpp main.cpp export.cpp topological.cpp params.cpp
OBJ:=$(SRC:.cpp=.o)
INCLUDES := -I $(BASE_DIR)/mindspore/lite/build
INCLUDES += -I $(BASE_DIR)/trc/system_test/release/ubuntu_x86/mindspore-lite-1.5.0-linux-x64/runtime/include/third_party
INCLUDES += -I $(BASE_DIR)/mindspore/lite
INCLUDES += -I $(BASE_DIR)/mindspore/core
INCLUDES += -I $(BASE_DIR)/mindspore/ccsrc/backend/kernel_compiler/cpu
CFLAGS:=-g -O0 $(INCLUDES) 
LDFLAGS:= -L $(BASE_DIR)/trc/system_test/release/ubuntu_x86/mindspore-lite-1.5.0-linux-x64/runtime/lib \
-l mindspore-lite -pthread -Wl,-rpath,$(BASE_DIR)/trc/system_test/release/ubuntu_x86/mindspore-lite-1.5.0-linux-x64/runtime/lib



all:$(APP)



$(APP): $(OBJ) 
	$(CXX)  $(OBJ) $(LIBS) $(LDFLAGS) -o $@

$(OBJ):$(wildcard *.hpp)

clean:
	rm *.o $(APP)

%.o:%.cpp
	$(CXX) $(CFLAGS) -c $< -o $@