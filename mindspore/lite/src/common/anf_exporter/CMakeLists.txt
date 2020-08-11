
file(GLOB ANF_SRC_LIST RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
"*.cc"
"anf_populater/*.cc"
)

if ( SUPPORT_TRAIN )
        file(GLOB ANF_SRC_LIST_GRAD RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} 
        "anf_populater_grad/*.cc"
        )
endif()
#message(FATAL_ERROR ${ANF_SRC_LIST_GRAD})
add_library(anf_exporter_mid OBJECT
        ${ANF_SRC_LIST}
        ${ANF_SRC_LIST_GRAD}
        )

