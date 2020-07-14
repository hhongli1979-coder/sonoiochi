file(GLOB_RECURSE ANF_TO_FB_SRC_LIST ${CMAKE_CURRENT_SOURCE_DIR}/*.cc)
add_library(anf2fb_min OBJECT
        ${ANF_TO_FB_SRC_LIST}
        )
