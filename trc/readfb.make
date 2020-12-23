APP:=readfb 

SRC:=readfb.cc 
OBJ:=$(SRC:.cc=.o)

CFLAGS = -g

CFLAGS += -I ../mindspore/lite  \
<<<<<<< HEAD
          -I ../mindspore/lite/build \
          -I ../mindspore/lite/build/_deps/flatbuffers-src/include/ \
          -I ../mindspore
=======
-I ../mindspore/lite/build \
-I ../mindspore/lite/build/_deps/flatbuffers-src/include/ \
-I ../mindspore
>>>>>>> tod_m

LDFLAGS += ../mindspore/lite/build/_deps/flatbuffers-src/_build/libflatbuffers.a

all:$(APP)

$(APP): $(OBJ)
	$(CXX)  $(OBJ) $(LDFLAGS) -o $@

clean:
	rm *.o $(APP)


%.o:%.cc
	$(CXX) $(CFLAGS) -c $< -o $@
