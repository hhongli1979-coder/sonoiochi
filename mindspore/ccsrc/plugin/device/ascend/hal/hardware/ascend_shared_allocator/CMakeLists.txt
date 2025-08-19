include_directories($ENV{TORCH_NPU_LIB_PATH}/include)
link_directories($ENV{TORCH_NPU_LIB_PATH}/lib)
include_directories($ENV{TORCH_LIB_PATH}/include)
link_directories($ENV{TORCH_LIB_PATH}/lib)

add_compile_options(-Wno-unused-variable)
add_compile_options(-Wno-unused-function)

add_library(ascend_shared_allocator SHARED
    ascend_shared_allocator
)
add_dependencies(ascend_shared_allocator
    mindspore_ascend
)
target_link_libraries(ascend_shared_allocator PRIVATE mindspore_core mindspore_ascend -ltorch -ltorch_npu -lc10)
