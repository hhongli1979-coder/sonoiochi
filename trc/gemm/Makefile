BASE_DIR=$(realpath ../..)
ADB= /opt/tools/platform-tools/adb

DEVICE:= MUN0218929013469
WORK_DIR := /data/local/$(USER)
APP:=gemm_runner
MSLIB:=mindspore-lite-train
MSDIR:=$(BASE_DIR)/mindspore/lite/build/src
MDLIB:=minddata-lite
MDDIR:=$(BASE_DIR)/mindspore/lite/build/minddata
JPGLIB:=jpeg
JPGDIR:=$(BASE_DIR)/mindspore/lite/build/_deps/jpeg_turbo-src/_build
JPGTLIB:=turbojpeg



SRC:=gemm_runner.cc 
OBJ:=$(SRC:.cc=.o)

CFLAGS := -g -std=c++17 \
	-I $(BASE_DIR)/mindspore/ccsrc/backend/kernel_compiler/cpu \
	-I $(BASE_DIR)/mindspore/lite \
	-I $(BASE_DIR)/mindspore/lite/build \
	-I $(BASE_DIR)/mindspore/lite/nnacl \
	-I $(BASE_DIR)/mindspore/core \
	-I $(BASE_DIR)/third_party/flatbuffers/include \
	-I $(BASE_DIR)/third_party/securec/include  \
	-I $(BASE_DIR)/graphengine/third_party/fwkacllib/inc \
	

LIBFLAG := -L$(MSDIR) -l$(MSLIB) \
           -L$(MDDIR) -l$(MDLIB) \
		   -L$(JPGDIR) -l$(JPGLIB) -l$(JPGTLIB) \
		   		   
RPATH := -Wl,-rpath,$(MSDIR) -Wl,-rpath,$(MDDIR) -Wl,-rpath,$(JPGDIR)

STATICFLAGS := $(MSDIR)/lib$(MSLIB).a $(MDDIR)/lib$(MDLIB).a $(JPGDIR)/lib$(JPGLIB).a
LDFLAG += $(LIBFLAG) $(RPATH) -lpthread

ifeq ($(TARGET),rpi4)
CXX := aarch64-linux-gnu-g++-10
LD :=  aarch64-linux-gnu-ld
#LDFLAGS = $(BASE_DIR)/mindspore/lite/build//src/libmindspore-lite.a -pthread
LDFLAGS += -ldl $(LIBFLAG)
endif    
ifeq ($(TARGET),arm64)
RPATH = -rpath $(WORK_DIR)
CXX := ${ANDROID_NDK}/toolchains/llvm/prebuilt/linux-x86_64/bin/clang++
CFLAGS  += --target=aarch64-none-linux-android21 \
           --gcc-toolchain=${ANDROID_NDK}/toolchains/llvm/prebuilt/linux-x86_64 \
           --sysroot=${ANDROID_NDK}/toolchains/llvm/prebuilt/linux-x86_64/sysroot 

LDFLAGS := --target=aarch64-none-linux-android21 \
 --gcc-toolchain=${ANDROID_NDK}/toolchains/llvm/prebuilt/linux-x86_64 \
 --sysroot=${ANDROID_NDK}/toolchains/llvm/prebuilt/linux-x86_64/sysroot 
LDFLAGS += -pthread -llog -latomic -lm
LDFLAGS += $(LIBFLAG) $(RPATH) 
LDFLAGS += -fsanitize=address
DEFINES := -DENABLE_NEON -DENABLE_FP16 -DENABLE_ARM64 -DENABLE_ARM 
CFLAGS += -march=armv8.2-a+dotprod+fp16
CFLAGS += $(DEFINES) 
CFLAGS += -fsanitize=address -fno-omit-frame-pointer
endif




#LDFLAGS += ../build/mindspore/_deps/protobuf-src/_build/libprotobuf.a
#LDFLAGS += ../third_party/protobuf/src/.libs/libprotobuf.a

all:$(APP) install

$(APP): $(OBJ) $(MSDIR)/lib$(MSLIB).so $(MDDIR)/lib$(MDLIB).so
	$(CXX)  $(OBJ) $(LDFLAGS) -o $@

clean:
	rm *.o $(APP)


%.o:%.cc
	$(CXX) $(CFLAGS) -c $< -o $@


install:
ifeq ($(TARGET),arm64)
	$(ADB) -s $(DEVICE) push $(MSDIR)/lib$(MSLIB).so $(WORK_DIR)
	$(ADB) -s $(DEVICE) push $(MDDIR)/lib$(MDLIB).so $(WORK_DIR)
	$(ADB) -s $(DEVICE) push $(JPGDIR)/lib$(JPGLIB).so $(WORK_DIR)
	$(ADB) -s $(DEVICE) push $(JPGDIR)/lib$(JPGTLIB).so $(WORK_DIR)
	$(ADB) -s $(DEVICE) push $(APP) $(WORK_DIR)
endif
