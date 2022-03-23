BASE_DIR=$(shell git rev-parse --show-toplevel)
APP:=lenet

SRC:=main.cc mobilenetv2.cc Lenet.cc
OBJ:=$(SRC:.cc=.o)
INCLUDES := -I $(BASE_DIR)/mindspore/lite/build/schema
INCLUDES += -I $(BASE_DIR)/mindspore/lite/build
#INCLUDES += -I $(BASE_DIR)/trc/system_test/release/ubuntu_x86/mindspore-lite-1.5.0-linux-x64/runtime/include/third_party
INCLUDES += -I $(BASE_DIR)/mindspore/lite/build/_deps/flatbuffers-src/include/
INCLUDES += -I $(BASE_DIR)/third_party/securec/include
INCLUDES += -I $(BASE_DIR)/mindspore/ccsrc/plugin/device/cpu/kernel
INCLUDES += -I $(BASE_DIR)/mindspore/core/mindrt/src
INCLUDES += -I $(BASE_DIR)/third_party
INCLUDES += -I $(BASE_DIR)/mindspore/lite
INCLUDES += -I $(BASE_DIR)/mindspore/core
INCLUDES += -I $(BASE_DIR)/mindspore/ccsrc
INCLUDES += -I ${BASE_DIR}

INCLUDES_API:=-I ${BASE_DIR} -I ${BASE_DIR}/mindspore/core



MSLIB:= #${BASE_DIR}/mindspore/lite/build/src
RUNTIME:=$(BASE_DIR)/mindspore/lite/build/src
OPENCV:= $(BASE_DIR)/third_party/opencv/build/lib
MINDDATA:=$(BASE_DIR)/mindspore/lite/build/minddata
JPEG:=$(BASE_DIR)/mindspore/lite/test/do_test
CFLAGS:=-g -O0 -fno-rtti -std=c++17 $(INCLUDES) $(DEFINES)
API_CFLAGS:=-g -O0 -fno-rtti -std=c++17 $(INCLUDES_API) $(DEFINES) -D_API


LDFLAGS:= -L $(RUNTIME) -L $(MINDDATA) \
		  -l mindspore-lite \
		  -l mindspore-lite-train \
		  -pthread \
		  -Wl,-rpath,$(RUNTIME) \
		  -Wl,-rpath,$(OPENCV) \
		  -Wl,-rpath,$(MINDDATA) \
		  -Wl,-rpath,$(JPEG)



all:$(APP)

test: test.o
	$(CXX)  $^ $(LIBS) $(LDFLAGS) -o $@

$(APP): $(OBJ) 
	$(CXX)  $(OBJ) $(LIBS) $(LDFLAGS) -o $@

$(OBJ) test.o:$(wildcard *.h) $(wildcard $(BASE_DIR)/mindspore/lite/src/expression/*.h)

api: CFLAGS:=$(API_CFLAGS)
 
api: api.o mobilenetv2.o
	$(CXX) $^ $(LIBS) $(LDFLAGS) -o $@


clean:
	rm *.o $(APP) test lenet api

%.o:%.cc
	$(CXX) $(CFLAGS) -c $< -o $@


run_lenet:
	LD_LIBRARY_PATH=$(MINDDATA):$(RUNTIME):$(JPEG) ./lenet -m lenet
run_mnv2:
	LD_LIBRARY_PATH=$(MINDDATA):$(RUNTIME):$(JPEG) $(debug) ./lenet -m mobilenetv2	
run_test_mnv2:
	#./make_model.sh mobilenetv2
	LD_LIBRARY_PATH=$(MINDDATA):$(RUNTIME):$(JPEG) $(debug) ./test  -m mobilenetv2 -f ../system_test/models_train/mobilenetv2_fwd.mindir.ms	
	./tod_benchmark.sh 2 
run_test_lenet:
	#./make_model.sh lenet
	LD_LIBRARY_PATH=$(MINDDATA):$(RUNTIME):$(JPEG) ./test  -m lenet -f ../system_test/models_train/lenet_fwd.mindir.ms
	./tod_benchmark.sh 3
run_api:
	LD_LIBRARY_PATH=$(MINDDATA):$(RUNTIME):$(JPEG) $(arg) ${debug} ./api
