file(GLOB_RECURSE _CURRENT_SRC_FILES RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} "*.cc")
set_property(SOURCE ${_CURRENT_SRC_FILES} PROPERTY COMPILE_DEFINITIONS SUBMODULE_ID=mindspore::SubModuleId::SM_MD)
if (NOT ENABLE_ANDROID)
    add_library(API OBJECT
                de_pipeline.cc
                python_bindings.cc
               )
    target_include_directories(APItoPython PRIVATE ${pybind11_INCLUDE_DIRS})
else()
    add_library(API OBJECT
                datasets.cc
                iterator.cc
                transforms.cc
                samplers.cc
               )
endif()
