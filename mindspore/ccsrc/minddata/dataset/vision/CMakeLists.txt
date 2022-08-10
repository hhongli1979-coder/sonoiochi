#add_subdirectory(ir)
#add_subdirectory(kernels)

file(GLOB _CURRENT_SRC_FILES RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} "*.cc")
set_property(SOURCE ${_CURRENT_SRC_FILES} PROPERTY COMPILE_DEFINITIONS SUBMODULE_ID=mindspore::SubModuleId::SM_MD)
add_library(vision OBJECT
        read_file.cc
        read_image.cc
        encode_jpeg.cc
        encode_png.cc
        write_file.cc
        write_jpeg.cc
        write_png.cc
        )

#add_dependencies(vision vision-kernels)

