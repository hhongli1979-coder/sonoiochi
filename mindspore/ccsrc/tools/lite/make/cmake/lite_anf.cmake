include(${CMAKE_CURRENT_SOURCE_DIR}/../make/cmake/sources.cmake)

add_library(minnieir SHARED
        ${MINNIE_SRC}
        )
#add_dependencies(minnieir minnie_fbs)
target_link_libraries(minnieir ${SECUREC_LIBRARY})
