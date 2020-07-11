# add shared link library
set(COMMON_SRC
        ${CMAKE_CURRENT_SOURCE_DIR}/../flag/flag_parser.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../../common/file_utils.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../../common/utils.cc
        )

add_executable(benchmark
        ${CMAKE_CURRENT_SOURCE_DIR}/main.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/benchmark.cc
        ${COMMON_SRC})
target_link_libraries(benchmark mindspore-lite ${SECUREC_LIBRARY})
