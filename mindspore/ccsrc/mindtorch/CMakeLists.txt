file(GLOB MINDTORCH_SRC_LIST ./*.cc)
add_library(mindtorh_adapter SHARED ${MINDTORCH_SRC_LIST})

