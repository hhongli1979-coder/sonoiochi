BASE_DIR=$(realpath ../..)
APP:=lenet

SRC:=cfg.cpp Lenet.cpp node.cpp ops.cpp expr.cpp main.cpp 
OBJ:=$(SRC:.cpp=.o)
CFLAGS:=-g -O0 


all:$(APP)



$(APP): $(OBJ) 
	$(CXX)  $(OBJ) $(LDFLAGS) -o $@

$(OBJ):$(wildcard *.hpp)

clean:
	rm *.o $(APP)

%.o:%.cpp
	$(CXX) $(CFLAGS) -c $< -o $@