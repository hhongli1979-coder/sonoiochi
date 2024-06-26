project(mindrt_util)
include_directories(include)

set(SOURCE_FILES
        src/mindrt_util.cc)

add_library(mindrt_util SHARED ${SOURCE_FILES})
