message("build Ascend ut testcases...")

# project for ascend C++ unit test
project(ut)

set(PROJECT_DIR "${PROJECT_SOURCE_DIR}/../../../..")
if(ENABLE_DUMP_IR)
    add_compile_definitions(ENABLE_DUMP_IR)
endif(ENABLE_DUMP_IR)
add_compile_definitions(ENABLE_D)

#add python lib and include for all ut executables;
message("PYTHON_INCLUDE_DIRS = ${PYTHON_INCLUDE_DIRS}")
message("PYTHON_LIBRARIES = ${PYTHON_LIBRARIES}")
include_directories(${PYTHON_INCLUDE_DIRS})
include_directories(${MS_CCSRC_PATH})
include_directories(${CMAKE_SOURCE_DIR}/mindspore/core)
include_directories(${CMAKE_CURRENT_SOURCE_DIR})
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/..)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/stub/runtime/)
include_directories(${CMAKE_BINARY_DIR})
include_directories(${CUDA_INCLUDE_DIRS})
MESSAGE("check  ut_test ${CMAKE_BINARY_DIR}")

link_directories(${MS_CCSRC_BUILD_PATH})

if(ENABLE_MINDDATA)
    add_definitions(-D ENABLE_MINDDATA)
    link_directories(${MS_CCSRC_BUILD_PATH}/minddata/dataset)
    link_directories(${MS_CCSRC_BUILD_PATH}/minddata/mindrecord)
endif()

include_directories(${CMAKE_SOURCE_DIR}/mindspore/ccsrc/minddata/dataset/kernels/image)
file(GLOB_RECURSE UT_SRCS RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
        ./debugger/*.cc
        ../stub/*.cc
        ../common/*.cc
        )

list(REMOVE_ITEM UT_SRCS "../stub/runtime/cuda.cc")
list(REMOVE_ITEM UT_SRCS "../stub/runtime/cuda_runtime_api.cc")
list(REMOVE_ITEM UT_SRCS "../common/backend_common_test.cc")
list(REMOVE_ITEM UT_SRCS "../common/trans_test.cc")

file(GLOB_RECURSE MINDSPORE_SRC_LIST RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
        "../../../../mindspore/ccsrc/pybind_api/*.cc"
        "../../../../mindspore/ccsrc/frontend/optimizer/*.cc"
        "../../../../mindspore/ccsrc/frontend/parallel/*.cc"
        "../../../../mindspore/ccsrc/frontend/operator/*.cc"
        # dont remove the 4 lines above
        "../../../../mindspore/ccsrc/debug/data_dump/dump_json_parser.cc"
        "../../../../mindspore/ccsrc/debug/common.cc"
        "../../../../mindspore/ccsrc/runtime/device/ascend/profiling/profiling_manager.cc"
        "../../../../mindspore/ccsrc/runtime/device/ascend/profiling/profiling_engine_impl.cc"
        "../../../../mindspore/ccsrc/runtime/device/kernel_runtime.cc"
        "../../../../mindspore/ccsrc/runtime/device/memory_manager.cc"
        "../../../../mindspore/ccsrc/runtime/device/kernel_runtime_manager.cc"
        "../../../../mindspore/ccsrc/runtime/device/kernel_info.cc"
        "../../../../mindspore/ccsrc/runtime/device/ascend/profiling/*.cc"
        "../../../../mindspore/ccsrc/runtime/device/ascend/kernel_select_ascend.cc"
        "../../../../mindspore/ccsrc/runtime/device/ascend/kernel_select_graph_kernel.cc"
        "../../../../mindspore/ccsrc/runtime/device/convert_tensor_utils.cc"
        "../../../../mindspore/ccsrc/runtime/device/ascend/kernel_build_ascend.cc"
        "../../../../mindspore/ccsrc/runtime/device/ascend/ascend_kernel_runtime.cc"
        "../../../../mindspore/ccsrc/runtime/device/ascend/ascend_memory_manager.cc"
        "../../../../mindspore/ccsrc/runtime/device/ascend/ascend_device_address.cc"
        "../../../../mindspore/ccsrc/runtime/device/ascend/ascend_memory_pool.cc"
        "../../../../mindspore/ccsrc/backend/kernel_compiler/cpu/cpu_kernel.cc"
        "../../../../mindspore/ccsrc/backend/kernel_compiler/cpu/cpu_kernel_factory.cc"
        "../../../../mindspore/ccsrc/backend/kernel_compiler/cpu/sparse_apply_adam_cpu_kernel.cc"
        "../../../../mindspore/ccsrc/backend/kernel_compiler/cpu/sparse_apply_ftrl_cpu_kernel.cc"
        "../../../../mindspore/ccsrc/backend/kernel_compiler/cpu/sparse_apply_lazy_adam_cpu_kernel.cc"
        "../../../../mindspore/ccsrc/backend/kernel_compiler/cpu/sparse_apply_proximal_adagrad_cpu_kernel.cc"
        "../../../../mindspore/ccsrc/backend/kernel_compiler/cpu/unique_cpu_kernel.cc"
        "../../../../mindspore/ccsrc/backend/kernel_compiler/cpu/unique_with_pad_cpu_kernel.cc"
        "../../../../mindspore/ccsrc/backend/kernel_compiler/akg/*.cc"
        "../../../../mindspore/ccsrc/backend/kernel_compiler/rts/*.cc"
        "../../../../mindspore/ccsrc/backend/kernel_compiler/hccl/*.cc"
        "../../../../mindspore/ccsrc/backend/kernel_compiler/kernel_query.cc"
        "../../../../mindspore/ccsrc/backend/kernel_compiler/aicpu/aicpu_kernel_metadata.cc"
        "../../../../mindspore/ccsrc/backend/kernel_compiler/rts/rt_kernel_info.cc"
        "../../../../mindspore/ccsrc/backend/kernel_compiler/tbe/*.cc"
        "../../../../mindspore/ccsrc/backend/optimizer/ascend/*.cc"
        "../../../../mindspore/ccsrc/backend/optimizer/graph_kernel/*.cc"
        "../../../../mindspore/ccsrc/backend/session/anf_runtime_algorithm.cc"
        "../../../../mindspore/ccsrc/backend/session/ascend_session.cc"
        "../../../../mindspore/ccsrc/backend/session/ascend_control_parser.cc"
        "../../../../mindspore/ccsrc/backend/session/kernel_graph.cc"
        "../../../../mindspore/ccsrc/backend/session/session_basic.cc"
        "../../../../mindspore/ccsrc/backend/session/executor.cc"
        "../../../../mindspore/ccsrc/backend/session/executor_manager.cc"
        "../../../../mindspore/ccsrc/backend/session/session_factory.cc"
        "../../../../mindspore/ccsrc/backend/session/kernel_build_client.cc"
        "../../../../mindspore/ccsrc/transform/graph_ir/*.cc"
        "../../../../mindspore/ccsrc/transform/graph_ir/op_declare/*.cc"
        )

list(REMOVE_ITEM MINDSPORE_SRC_LIST "../../../../mindspore/ccsrc/frontend/parallel/strategy_checkpoint/parallel_strategy_checkpoint.cc")
list(REMOVE_ITEM MINDSPORE_SRC_LIST "../../../../mindspore/ccsrc/frontend/parallel/ps/util.cc")
list(REMOVE_ITEM MINDSPORE_SRC_LIST "../../../../mindspore/ccsrc/frontend/parallel/ps/scheduler.cc")
list(REMOVE_ITEM MINDSPORE_SRC_LIST "../../../../mindspore/ccsrc/frontend/parallel/ps/optimizer_info.cc")
list(REMOVE_ITEM MINDSPORE_SRC_LIST "../../../../mindspore/ccsrc/frontend/parallel/ps/optimizer_info_builder.cc")
list(REMOVE_ITEM MINDSPORE_SRC_LIST "../../../../mindspore/ccsrc/backend/optimizer/gpu/batch_norm_add_relu_fusion.cc")
list(REMOVE_ITEM MINDSPORE_SRC_LIST "../../../../mindspore/ccsrc/backend/optimizer/gpu/batch_norm_add_relu_grad_fusion.cc")
list(REMOVE_ITEM MINDSPORE_SRC_LIST "../../../../mindspore/ccsrc/backend/optimizer/gpu/batch_norm_relu_fusion.cc")
list(REMOVE_ITEM MINDSPORE_SRC_LIST "../../../../mindspore/ccsrc/backend/optimizer/gpu/batch_norm_relu_grad_fusion.cc")
list(REMOVE_ITEM MINDSPORE_SRC_LIST "../../../../mindspore/ccsrc/backend/kernel_compiler/akg/gpu/akg_gpu_kernel_build.cc")
list(REMOVE_ITEM MINDSPORE_SRC_LIST "../../../../mindspore/ccsrc/backend/kernel_compiler/akg/gpu/akg_gpu_kernel_mod.cc")

add_library(_ut_mindspore_obj OBJECT ${MINDSPORE_SRC_LIST})
add_library(_ut_ut_obj OBJECT ${UT_SRCS})
add_dependencies(_ut_ut_obj engine-cache-server)
add_executable(ut_tests $<TARGET_OBJECTS:_ut_ut_obj>
                        $<TARGET_OBJECTS:_ut_mindspore_obj>)

if (CMAKE_SYSTEM_NAME MATCHES "Linux")
    target_link_libraries(ut_tests PRIVATE mindspore::gtest mindspore::event mindspore::event_pthreads mindspore_gvar ${PYTHON_LIBRARIES} pthread util dl)
    if (ENABLE_MINDDATA)
        target_link_libraries(ut_tests PRIVATE _c_dataengine _c_mindrecord)
    endif()
else()
    target_link_libraries(ut_tests PRIVATE mindspore::gtest mindspore_gvar ${PYTHON_LIBRARIES})
endif()
if (USE_GLOG)
    target_link_libraries(ut_tests PRIVATE mindspore::glog)
endif()

target_link_libraries(ut_tests PRIVATE mindspore securec graph)

add_library(protobuf::libprotobuf ALIAS protobuf::protobuf)

# link grpc
if (EXISTS ${grpc_ROOT}/lib64)
    set(gRPC_DIR "${grpc_ROOT}/lib64/cmake/grpc")
else ()
    set(gRPC_DIR "${grpc_ROOT}/lib/cmake/grpc")
endif ()

find_package(gRPC CONFIG REQUIRED)
target_link_libraries(ut_tests PRIVATE gRPC::grpc++)
target_link_libraries(ut_tests PRIVATE gRPC::grpc++_reflection)
target_link_libraries(ut_tests PRIVATE protobuf::libprotobuf)
