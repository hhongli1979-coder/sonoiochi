include_directories(${CMAKE_CURRENT_SOURCE_DIR})

message("=== start compile cpu ops ===")
if(ENABLE_CPU)
    if(${CMAKE_HOST_SYSTEM_PROCESSOR} MATCHES "aarch64")
        set(PLATFORM_ARM64 "on")
        set(X86_64_SIMD "off")
    elseif(CMAKE_SYSTEM_NAME MATCHES "Darwin")
        set(X86_64_SIMD "off")
    elseif("${X86_64_SIMD}" STREQUAL "off" AND NOT ${ENABLE_ASAN})
        set(X86_64_SIMD "avx512")
    endif()
    add_subdirectory(nnacl)
endif()

if(CMAKE_SYSTEM_NAME MATCHES "Darwin")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-delete-non-abstract-non-virtual-dtor -Wno-overloaded-virtual")
endif()

if(${CMAKE_SYSTEM_NAME} MATCHES "Linux" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER 11)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wno-maybe-uninitialized")
endif()

if(ENABLE_CPU)
    file(GLOB CPU_SRC_LIST RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
        "*.cc"
        "eigen/*.cc"
        "mkldnn/*.cc"
        "ps/*.cc"
        "pyexecute/*.cc"
        "pyfunc/*.cc"
        "rl/*.cc"
        "custom/*.cc"
        "environ/*.cc"
        "rpc/*.cc"
        "utils/*.cc"
        "map_tensor/*.cc"
        "sequence/*.cc"
    )

    if(NOT BUILD_LITE)
        file(GLOB_RECURSE PYBOOST_CPU_SRC_LIST RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
            "pyboost/*.cc"
            "pyboost/auto_generate/*.cc"
            )
        list(APPEND CPU_SRC_LIST "${PYBOOST_CPU_SRC_LIST}")
    endif()

    if(NOT ENABLE_MPI)
        list(REMOVE_ITEM CPU_SRC_LIST "allgather_cpu_kernel.cc")
        list(REMOVE_ITEM CPU_SRC_LIST "reduce_scatter_cpu_kernel.cc")
        list(REMOVE_ITEM CPU_SRC_LIST "embedding_look_up_comm_grad_cpu_kernel.cc")
    endif()

    if(PLATFORM_ARM64)
        add_compile_definitions(ENABLE_ARM)
    endif()
endif()

if(BUILD_LITE)
    # mslite do not support python op
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mavx ")
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -maxv ")
    string(REPLACE "-Wall" "" CMAKE_C_FLAGS ${CMAKE_C_FLAGS})
    string(REPLACE "-Wall" "" CMAKE_CXX_FLAGS ${CMAKE_CXX_FLAGS})
    list(REMOVE_ITEM CPU_SRC_LIST "pyexecute/py_execute_cpu_kernel.cc")
    list(REMOVE_ITEM CPU_SRC_LIST "pyfunc/py_func_cpu_kernel.cc")
endif()

if(NOT ENABLE_CPU OR WIN32)
    list(REMOVE_ITEM CPU_SRC_LIST "ps/apply_momentum_ps_kernel.cc")
    list(REMOVE_ITEM CPU_SRC_LIST "ps/embedding_look_up_proxy_kernel.cc")
    list(REMOVE_ITEM CPU_SRC_LIST "ps/embedding_look_up_ps_kernel.cc")
    list(REMOVE_ITEM CPU_SRC_LIST "ps/pserver_kernel.cc")
    list(REMOVE_ITEM CPU_SRC_LIST "ps/pull_kernel.cc")
    list(REMOVE_ITEM CPU_SRC_LIST "ps/push_kernel.cc")
    list(REMOVE_ITEM CPU_SRC_LIST "ps/sparse_apply_adam_ps_kernel.cc")
    list(REMOVE_ITEM CPU_SRC_LIST "ps/sparse_apply_ftrl_ps_kernel.cc")
    list(REMOVE_ITEM CPU_SRC_LIST "ps/sparse_apply_lazy_adam_ps_kernel.cc")
    list(REMOVE_ITEM CPU_SRC_LIST "allreduce_cpu_kernel.cc")
endif()

if(ENABLE_AKG AND ${CMAKE_SYSTEM_NAME} MATCHES "Linux" AND ENABLE_CPU)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fopenmp")
    file(GLOB_RECURSE AKG_CPU_SRC_LIST RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
        "akg/*.cc"
        "dynamic_akg/*.cc"
    )
endif()

set(CPU_SRC_LIST ${CPU_SRC_LIST} ${AKG_CPU_SRC_LIST})
set_property(SOURCE ${CPU_SRC_LIST}
        PROPERTY COMPILE_DEFINITIONS SUBMODULE_ID=mindspore::SubModuleId::SM_KERNEL)
if(ENABLE_CPU)
    set(CPU_OBJECT_COUNT 1)
    src_separate_compile(
        OBJECT_NAME _mindspore_ops_cpu_kernel_obj
        OBJECT_SIZE CPU_OBJECT_COUNT
        SRC_LIST ${CPU_SRC_LIST})
    set(CPU_KERNEL_OBJECT_COUNT "${CPU_OBJECT_COUNT}" PARENT_SCOPE)
    set(CPU_KERNEL_OBJECT_COUNT "${CPU_OBJECT_COUNT}")
endif()

set(CPU_KERNEL_OBJECTS "")
foreach(number RANGE 1 ${CPU_KERNEL_OBJECT_COUNT})
    if(TARGET _mindspore_ops_cpu_kernel_obj_${number})
        list(APPEND CPU_KERNEL_OBJECTS $<TARGET_OBJECTS:_mindspore_ops_cpu_kernel_obj_${number}>)
        add_dependencies(_mindspore_ops_cpu_kernel_obj_${number} proto_input)
        if(CMAKE_SYSTEM_NAME MATCHES "Windows")
            target_compile_definitions(_mindspore_ops_cpu_kernel_obj_${number} PRIVATE OPS_HOST_DLL)
        endif()
    endif()
endforeach()
set(OPS_HOST_OBJECTS ${CPU_KERNEL_OBJECTS} PARENT_SCOPE)

if((NOT ENABLE_CPU) OR (BUILD_LITE OR ENABLE_TESTCASES))
    add_library(mindspore_ops_host INTERFACE)
else()
    add_library(mindspore_ops_host SHARED ${CPU_KERNEL_OBJECTS})
    target_link_libraries(mindspore_ops_host PRIVATE mindspore_core mindspore_ops
                          mindspore_common mindspore_ops_kernel_common mindspore_backend mindspore_pyboost
                          nnacl mindspore::dnnl mindspore::mkldnn)
    target_link_libraries(mindspore_ops_host PRIVATE securec)
    set_target_properties(mindspore_ops_host PROPERTIES INSTALL_RPATH
            "$ORIGIN:$ORIGIN/..")
endif()