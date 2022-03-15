set(BACKEND_SUB_COMP
        profiler ps fl distributed
        kernel
        common/mem_reuse
        backend/common/optimizer
        backend/common/pass
        backend/common/session
        backend/common/somas
        common/graph_kernel
        backend/graph_compiler
        runtime/collective
        runtime/device
        runtime/graph_scheduler
        runtime/hardware
        runtime/pynative
        plugin/device/ascend/hal/device
        plugin/device/ascend/hal/hardware
        plugin/device/ascend/hal/hccl_adapter
        plugin/device/ascend/kernel
        plugin/device/ascend/optimizer
        plugin/device/cpu/hal/device
        plugin/device/cpu/hal/hardware
        plugin/device/cpu/kernel
        plugin/device/cpu/optimizer
        plugin/device/gpu/hal/device
        plugin/device/gpu/hal/hardware
        plugin/device/gpu/kernel
        plugin/device/gpu/optimizer
        )

foreach(_comp ${BACKEND_SUB_COMP})
    add_subdirectory(${_comp})
    string(REPLACE "/" "_" sub ${_comp})
    if(TARGET _mindspore_${sub}_obj)
        list(APPEND BACKEND_SUB_OBJECTS_SRC $<TARGET_OBJECTS:_mindspore_${sub}_obj>)
        add_dependencies(_mindspore_${sub}_obj proto_input)
        if(CMAKE_SYSTEM_NAME MATCHES "Windows")
            target_compile_definitions(_mindspore_${sub}_obj PRIVATE BACKEND_DLL)
        endif()
    endif()
endforeach()

set_property(SOURCE ${BACKEND_SUB_OBJECTS_SRC} PROPERTY COMPILE_DEFINITIONS SUBMODULE_ID=mindspore::SubModuleId::SM_ME)
add_library(mindspore_backend SHARED ${BACKEND_SUB_OBJECTS_SRC})
add_library(mindspore_backend_static STATIC ${BACKEND_SUB_OBJECTS_SRC})
if(CMAKE_SYSTEM_NAME MATCHES "Windows")
    target_link_libraries(mindspore_backend PRIVATE mindspore::pybind11_module mindspore_backend_debug)
else()
    target_link_libraries(mindspore_backend PRIVATE mindspore_debug)
endif()
target_link_libraries(mindspore_backend PRIVATE mindspore_core mindspore_common proto_input mindspore::protobuf)
target_link_libraries(mindspore_backend PRIVATE securec)
set_target_properties(mindspore_backend PROPERTIES INSTALL_RPATH $ORIGIN)
if(ENABLE_CPU AND NOT WIN32)
    target_link_libraries(mindspore_backend PRIVATE ps_cache)
endif()

if(ENABLE_CPU)
    target_link_libraries(mindspore_backend PRIVATE mindspore::dnnl mindspore::mkldnn nnacl)
endif()

if(ENABLE_GPU)
    message("add gpu lib to mindspore_backend")
    target_link_libraries(mindspore_backend PRIVATE gpu_cuda_lib gpu_queue cublas cuda_ops
            ${CUDA_PATH}/lib64/libcurand.so
            ${CUDNN_LIBRARY_PATH}
            ${CUDA_PATH}/lib64/libcudart.so
            ${CUDA_PATH}/lib64/stubs/libcuda.so
            ${CUDA_PATH}/lib64/libcusolver.so
            ${CUDA_PATH}/lib64/libcufft.so)
    if(${CMAKE_SYSTEM_NAME} MATCHES "Linux")
        target_link_libraries(mindspore_backend PRIVATE mindspore::crypto mindspore::ssl)
    endif()
endif()