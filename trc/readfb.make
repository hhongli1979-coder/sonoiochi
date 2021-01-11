APP:=readfb 

SRC:=readfb.cc 
OBJ:=$(SRC:.cc=.o)

CFLAGS = -g

CFLAGS += -I ../mindspore/lite  \
          -I ../mindspore/lite/build \
          -I ../mindspore/lite/build/_deps/flatbuffers-src/include/ \
          -I ../mindspore

LDFLAGS += ../mindspore/lite/build/_deps/flatbuffers-src/_build/libflatbuffers.a

all:$(APP)

$(APP): $(OBJ)
	$(CXX)  $(OBJ) $(LDFLAGS) -o $@

clean:
	rm *.o $(APP)


%.o:%.cc
	$(CXX) $(CFLAGS) -c $< -o $@
