include_directories(${CMAKE_CURRENT_SOURCE_DIR})
include_directories(${CMAKE_BINARY_DIR})

file(GLOB_RECURSE _RES_MANAGER_UTILS_LIST RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
        "*.cc")
set_property(SOURCE ${_RES_MANAGER_UTILS_LIST} PROPERTY COMPILE_DEFINITIONS SUBMODULE_ID=mindspore::SubModuleId::SM_DEVICE)
add_library(_mindspore_res_manager_utils_obj OBJECT ${_RES_MANAGER_UTILS_LIST})
