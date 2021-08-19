set(REG_SRC
    ${CMAKE_CURRENT_SOURCE_DIR}/user_kernel_register.cc
    ${LITE_DIR}/src/registry/kernel_interface.cc
    ${LITE_DIR}/src/registry/kernel_interface_registry.cc
    ${LITE_DIR}/src/registry/register_kernel.cc
    ${LITE_DIR}/src/registry/register_kernel_impl.cc
    ${LITE_DIR}/src/tensor.cc
    ${LITE_DIR}/src/cxx_api/tensor_utils.cc
    ${LITE_DIR}/src/cxx_api/types.cc
    ${LITE_DIR}/src/cxx_api/tensor/tensor_impl.cc
    )
add_library(registry SHARED ${REG_SRC})
add_dependencies(registry fbs_src)
