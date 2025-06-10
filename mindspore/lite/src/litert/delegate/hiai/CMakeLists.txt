include_directories(${DDK_PATH})
file(GLOB_RECURSE HIAI_NPU_RUNTIME_SRC
        ${CMAKE_CURRENT_SOURCE_DIR}/*.cc)

link_directories(${ANDROID_NDK}/sources/cxx-stl/llvm-libc++/libs/arm64-v8a)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -DANDROID_STL=c++_shared")
add_library(c++_shared SHARED IMPORTED)
set_target_properties(c++_shared PROPERTIES IMPORTED_LOCATION ${ANDROID_NDK}/sources/cxx-stl/llvm-libc++/libs/arm64-v8a/libc++_shared.so)
add_library(hiai SHARED IMPORTED)
set_target_properties(hiai PROPERTIES IMPORTED_LOCATION ${DDK_LIB_PATH}/libhiai.so)
add_library(hiai_ir SHARED IMPORTED)
set_target_properties(hiai_ir PROPERTIES IMPORTED_LOCATION ${DDK_LIB_PATH}/libhiai_ir.so)
add_library(hiai_ir_build SHARED IMPORTED)
set_target_properties(hiai_ir_build PROPERTIES IMPORTED_LOCATION ${DDK_LIB_PATH}/libhiai_ir_build.so)
add_library(hiai_model_compatible SHARED IMPORTED)
set_target_properties(hiai_model_compatible PROPERTIES IMPORTED_LOCATION ${DDK_LIB_PATH}/libhiai_model_compatible.so)

add_library(hiai_kernel_mid OBJECT ${HIAI_NPU_RUNTIME_SRC})
add_dependencies(hiai_kernel_mid fbs_src)
target_link_libraries(
        hiai_kernel_mid
        hiai
        hiai_ir
        hiai_ir_build
        hiai_model_compatible
        c++_shared
)