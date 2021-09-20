file(GLOB CONVERTER_REG_SRC ${CMAKE_CURRENT_SOURCE_DIR}/*.cc)
set_property(SOURCE ${CONVERTER_REG_SRC} PROPERTY COMPILE_DEFINITIONS SUBMODULE_ID=mindspore::SubModuleId::SM_LITE)
add_library(converter_reg_mid OBJECT ${CONVERTER_REG_SRC})

add_dependencies(converter_reg_mid fbs_src)
add_dependencies(converter_reg_mid fbs_inner_src)
