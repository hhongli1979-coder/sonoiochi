# add shared link library
if(TARGET_HI3516)
    include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../../../../third_party/hi3516_sdk/include)
    link_directories(${CMAKE_CURRENT_SOURCE_DIR}/../../../../third_party/hi3516_sdk/lib)
    set(CMAKE_SKIP_BUILD_RPATH on)
    set(COMMON_SRC
            ${CMAKE_CURRENT_SOURCE_DIR}/../common/flag_parser.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/../common/nnie_util.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/../../src/common/file_utils.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/../../src/common/utils.cc
            )
else()
    set(COMMON_SRC
            ${CMAKE_CURRENT_SOURCE_DIR}/../common/flag_parser.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/../../src/common/file_utils.cc
            ${CMAKE_CURRENT_SOURCE_DIR}/../../src/common/utils.cc
            )
endif()

add_executable(benchmark
        ${CMAKE_CURRENT_SOURCE_DIR}/main.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/benchmark.cc
        ${COMMON_SRC})

add_dependencies(benchmark fbs_src)


if(PLATFORM_ARM32 OR PLATFORM_ARM64)
    if(TARGET_HI3516)
        target_link_libraries(benchmark mindspore-lite pthread dl mpi)
    else()
        target_link_libraries(benchmark mindspore-lite)
    endif()
else()
    target_link_libraries(benchmark mindspore-lite pthread)
endif()
