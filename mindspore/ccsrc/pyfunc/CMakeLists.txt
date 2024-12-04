add_library(pyfunc_adapter SHARED pyboost_func_handler.cc)
target_compile_options(pyfunc_adapter PRIVATE -fPIC)
target_link_libraries(pyfunc_adapter PRIVATE mindspore mindspore_core mindspore_common pybind11::module)
