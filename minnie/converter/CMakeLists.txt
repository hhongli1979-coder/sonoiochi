#file(GLOB SCHEMA_FILES
#        ${MINNIE_DIR}/schema/inner/ms_generated.h
#        ${MINNIE_DIR}/schema/inner/op_generated.h)

include_directories(${MINNIE_DIR}/schema/inner/)

add_executable(converter
        ${CMAKE_CURRENT_SOURCE_DIR}/main.cc)
