APP:=readfb 

SRC:=readfb.cc 
OBJ:=$(SRC:.cc=.o)

CFLAGS = -g

CFLAGS += -I ../mindspore/lite  \
-I ../mindspore/lite/build \
-I ../third_party/flatbuffers/include \
-I ../mindspore

LDFLAGS += ../third_party/flatbuffers/build/libflatbuffers.a

all:$(APP)

$(APP): $(OBJ)
	$(CXX)  $(OBJ) $(LDFLAGS) -o $@

clean:
	rm *.o $(APP)


%.o:%.cc
	$(CXX) $(CFLAGS) -c $< -o $@
