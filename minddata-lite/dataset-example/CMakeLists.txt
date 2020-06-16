cmake_minimum_required(VERSION 3.12)
project(dataset-example)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fPIC -fvisibility=default")
option(ENABLE_ASAN "Enable Google Sanitizer to find memory bugs" OFF)

if (ENABLE_ANDROID)
add_compile_definitions(ENABLE_ANDROID)
endif()

if (ENABLE_X86)
  add_compile_definitions(ENABLE_X86)
endif()

include_directories(${3RD_DIR}/securec/include)
include_directories(${3RD_DIR}/flatbuffers/include)
include_directories(${3RD_DIR}/googletest/googletest/include)
include_directories(${3RD_DIR}/googletest/googlemock/include)
include_directories(${3RD_DIR}/securec/include)
include_directories(${MD_LITE_DIR}/../mindspore)
include_directories(.)
include_directories(./common)
include_directories(${MD_LITE_DIR}/../mindspore/ccsrc)
include_directories(${MD_LITE_DIR}/..)
include_directories(${MD_LITE_DIR}/dataset/include)

link_directories(${MD_LITE_DIR}/build/dataset)

SET(DE_EXAMPLE_SRCS
  album_dataset.cc
)

add_custom_target(dataset-example)

foreach( example ${DE_EXAMPLE_SRCS} )
  string( REPLACE ".cc" "" example_name ${example} )
  add_executable(${example_name} ${example})

  add_dependencies(${example_name} dataset_lite)
  add_dependencies(dataset-example ${example_name})

  target_link_libraries(${example_name} dataset_lite securec mindspore_gvar)
endforeach()

if (ENABLE_X86)
add_custom_command(TARGET dataset-example POST_BUILD
        COMMAND cp -r ${MD_LITE_DIR}/dataset-test/data ${MD_LITE_BUILD_DIR}/dataset-example/)
endif()


