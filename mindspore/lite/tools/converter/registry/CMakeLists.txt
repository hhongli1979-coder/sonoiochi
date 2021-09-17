set(KERNEL_REG_DIR ${TOP_DIR}/mindspore/lite/src/registry)
file(GLOB CONVERT_REG_SRC ${CMAKE_CURRENT_SOURCE_DIR}/*.cc)
file(GLOB KERNEL_REG_SRC ${KERNEL_REG_DIR}/*.cc)
set(REG_SRC
        ${CONVERT_REG_SRC}
        ${KERNEL_REG_SRC}
        )
set_property(SOURCE ${REG_SRC} PROPERTY COMPILE_DEFINITIONS SUBMODULE_ID=mindspore::SubModuleId::SM_LITE)
add_library(registry_mid OBJECT ${REG_SRC})
add_dependencies(registry_mid fbs_src)
add_dependencies(registry_mid fbs_inner_src)
