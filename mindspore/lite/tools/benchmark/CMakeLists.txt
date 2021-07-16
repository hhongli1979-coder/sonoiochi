# add shared link library
set(COMMON_SRC
        ${CMAKE_CURRENT_SOURCE_DIR}/../common/flag_parser.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../../src/common/file_utils.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/../../src/common/utils.cc
        )

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/../../../)


include_directories(${CMAKE_CURRENT_SOURCE_DIR}/nnie/third_patry/runtime)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/nnie/third_patry/runtime/include)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/nnie/third_patry/runtime/include/third_party)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/nnie/third_patry/hi3516_sdk)
link_directories(${CMAKE_CURRENT_SOURCE_DIR}/nnie/third_patry/hi3516_sdk/lib)
link_directories(${CMAKE_CURRENT_SOURCE_DIR}/nnie/third_patry/runtime/lib)
set(CMAKE_SKIP_BUILD_RPATH on)

add_executable(benchmark
        ${CMAKE_CURRENT_SOURCE_DIR}/main.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/run_benchmark.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/benchmark_base.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/benchmark.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/benchmark_unified_api.cc
        ${COMMON_SRC})

add_dependencies(benchmark fbs_src)

target_link_libraries(benchmark mindspore-lite mindspore::json pthread mslite_proposal
        mslite_nnie dl nnie mpi  VoiceEngine upvqe dnvqe securec)

