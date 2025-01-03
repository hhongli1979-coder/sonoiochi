add_library(ascend_shared_allocator SHARED
    ascend_shared_allocator
)
add_dependencies(ascend_shared_allocator
    mindspore_ascend
)
target_link_libraries(ascend_shared_allocator PRIVATE mindspore_ascend)
