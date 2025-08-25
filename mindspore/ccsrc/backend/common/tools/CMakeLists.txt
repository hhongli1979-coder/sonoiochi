file(GLOB_RECURSE _TOOLS_COMMON_SRC_FILES RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
        "*.cc"
        )

add_library(_mindspore_backend_common_tools_obj OBJECT ${_TOOLS_COMMON_SRC_FILES})