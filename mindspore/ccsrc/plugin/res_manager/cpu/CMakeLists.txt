include_directories(${CMAKE_CURRENT_SOURCE_DIR})
include_directories(${CMAKE_BINARY_DIR})
include_directories(${CMAKE_SOURCE_DIR}/mindspore/ccsrc)
include_directories(${CMAKE_SOURCE_DIR}/mindspore/ccsrc/runtime/device/res_manager)

file(GLOB_RECURSE _CPURES_MANAGER_LIST RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
        "*.cc")
set_property(SOURCE ${_CPURES_MANAGER_LIST} PROPERTY COMPILE_DEFINITIONS SUBMODULE_ID=mindspore::SubModuleId::SM_DEVICE)

add_subdirectory(${CMAKE_SOURCE_DIR}/mindspore/ccsrc/plugin/res_manager/cpu/cpu_mem_manager)
add_subdirectory(${CMAKE_SOURCE_DIR}/mindspore/ccsrc/plugin/res_manager/cpu/cpu_device_address)

list(APPEND _CPURES_MANAGER_LIST $<TARGET_OBJECTS:_mindspore_plugin_res_manager_cpu_cpu_device_address_obj>)
list(APPEND _CPURES_MANAGER_LIST $<TARGET_OBJECTS:_mindspore_plugin_res_manager_cpu_cpu_mem_manager_obj>)
add_library(mindspore_cpu_res_manager SHARED ${_CPURES_MANAGER_LIST})

target_link_libraries(mindspore_cpu_res_manager PRIVATE mindspore_core mindspore_res_manager)
set_target_properties(mindspore_cpu_res_manager PROPERTIES INSTALL_RPATH $ORIGIN)
