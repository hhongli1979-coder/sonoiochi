include_directories(${CMAKE_CURRENT_SOURCE_DIR})
include_directories(${CMAKE_BINARY_DIR})
include_directories(${CMAKE_SOURCE_DIR}/mindspore/ops)
include_directories(${CMAKE_SOURCE_DIR}/mindspore/ccsrc)
include_directories(${CMAKE_SOURCE_DIR}/mindspore/core/include)

file(GLOB_RECURSE RES_MANAGER_LIST RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
        "*.cc")
set_property(SOURCE ${RES_MANAGER_LIST} PROPERTY COMPILE_DEFINITIONS SUBMODULE_ID=mindspore::SubModuleId::SM_DEVICE)
add_library(mindspore_res_manager SHARED ${RES_MANAGER_LIST})
target_link_libraries(mindspore_res_manager PRIVATE mindspore_core mindspore_ops)
set_target_properties(mindspore_res_manager PROPERTIES INSTALL_RPATH $ORIGIN)
