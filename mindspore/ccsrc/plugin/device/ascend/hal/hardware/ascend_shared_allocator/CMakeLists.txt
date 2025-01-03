add_library(ascend_shared_allocator SHARED
    ascend_shared_allocator
)
target_link_libraries(ascend_shared_allocator PRIVATE mindspore_ascend)
