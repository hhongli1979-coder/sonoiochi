file(GLOB_RECURSE _CCSRC_MINDAPI_SRC_LIST RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
        "*.cc"
        )

add_library(_mindspore_mindapi_obj OBJECT ${_CCSRC_MINDAPI_SRC_LIST})
