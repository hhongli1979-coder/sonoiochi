include_directories(${CMAKE_SOURCE_DIR}/include)
add_library(pyfunc_adapter SHARED pyboost_func_handler.cc brop_irbuilder_handler.cc)

if(CMAKE_SYSTEM_NAME MATCHES "Windows")
    target_compile_options(pyfunc_adapter PRIVATE BUILDING_DLL)
endif()
target_compile_options(pyfunc_adapter PRIVATE -fPIC)
target_link_libraries(pyfunc_adapter PRIVATE mindspore mindspore_core mindspore_common mindspore_backend
        pybind11::module)
set_target_properties(pyfunc_adapter PROPERTIES INSTALL_RPATH $ORIGIN)
