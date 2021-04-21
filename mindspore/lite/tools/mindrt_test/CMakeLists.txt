# add shared link library

add_executable(mindrt_test
        ${CMAKE_CURRENT_SOURCE_DIR}/mindrt_test.cc)

if(PLATFORM_ARM32 OR PLATFORM_ARM64)
    target_link_libraries(mindrt_test mindspore-lite)
else()
    target_link_libraries(mindrt_test mindspore-lite pthread)
endif()

include_directories(../../)
include_directories(${TOP_DIR}/mindspore/core)
include_directories(${TOP_DIR}/mindspore/core/mindrt/src)
include_directories(${TOP_DIR}/mindspore/ccsrc/backend/kernel_compiler/cpu/)
