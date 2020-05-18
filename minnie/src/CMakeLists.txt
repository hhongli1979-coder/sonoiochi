#file(GLOB SCHEMA_FILES
#        ${MINNIE_DIR}/schema/ms_generated.h
#        ${MINNIE_DIR}/schema/op_generated.h)

include_directories(${MINNIE_DIR}/schema/)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../../mindspore/ccsrc)
set(OUT_SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../../mindspore/ccsrc/session)
add_library(minnie SHARED
#        ${OUT_SRC_DIR}/cpu_session.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/interface.cc
        )
