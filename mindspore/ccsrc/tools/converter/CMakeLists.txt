include_directories(${SRC_DIR}/schema/inner/)
include_directories(${SRC_DIR})
add_executable(converter
        ${CMAKE_CURRENT_SOURCE_DIR}/main.cc
#        ${CMAKE_CURRENT_SOURCE_DIR}/converter.cc
#        ${CMAKE_CURRENT_SOURCE_DIR}/converter_flags.cc
#        ${CMAKE_CURRENT_SOURCE_DIR}/graphdef_transform.cc
#        ${CMAKE_CURRENT_SOURCE_DIR}/optimizer.cc
        )
add_dependencies(converter minnie_fbs)
target_link_libraries(converter mindspore mindspore::protobuf mindspore::pybind11_module mindspore::glog mindspore_gvar ${PYTHON_LIBRARIES})
