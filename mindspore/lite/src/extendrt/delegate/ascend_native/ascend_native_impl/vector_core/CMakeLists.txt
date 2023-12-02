# npu
file(GLOB SRC
    ${CMAKE_CURRENT_SOURCE_DIR}/utils.cpp
)
set(ASCEND_CORE_TYPE "VectorCore")
set(ASCEND_TARGET ascend_native_vector)
add_library(${ASCEND_TARGET} SHARED ${SRC})
include(../common.cmake)

