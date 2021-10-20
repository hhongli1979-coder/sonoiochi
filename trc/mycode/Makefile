BASE_DIR=$(realpath ../..)
APP:=lenet

SRC:=Lenet.cpp module.cpp ops.cpp varp.cpp main.cpp 
OBJ:=$(SRC:.cpp=.o)
CFLAGS:=-g -O0 


all:$(APP)



$(APP): $(OBJ) 
	$(CXX)  $(OBJ) $(LDFLAGS) -o $@

$(OBJ):module.hpp

clean:
	rm *.o $(APP)

%.o:%.cpp
	$(CXX) $(CFLAGS) -c $< -o $@