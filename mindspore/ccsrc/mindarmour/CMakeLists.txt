file(GLOB_RECURSE MINDARMOUR_FILES RELATIVE ${CMAKE_CURRENT_SOURCE_DIR} "*.cc")

set(SERVER_FLATBUFFER_OUTPUT "${CMAKE_BINARY_DIR}/schema")
set(FBS_FILES
        ${CMAKE_CURRENT_SOURCE_DIR}/../../schema/cipher.fbs
        ${CMAKE_CURRENT_SOURCE_DIR}/../../schema/fl_job.fbs
        ${CMAKE_CURRENT_SOURCE_DIR}/../../schema/model.fbs
        ${CMAKE_CURRENT_SOURCE_DIR}/../../schema/ops.fbs
        )
#ms_build_flatbuffers(FBS_FILES ${CMAKE_CURRENT_SOURCE_DIR}../../schema generated_fbs_files ${SERVER_FLATBUFFER_OUTPUT})

#if (NOT (ENABLE_CPU AND (ENABLE_D OR ENABLE_GPU)))
#    list(REMOVE_ITEM MINDARMOUR_FILES "armour_server.cc")
#endif()

set_property(SOURCE ${MINDARMOUR_FILES} PROPERTY COMPILE_DEFINITIONS SUBMODULE_ID=mindspore::SubModuleId::SM_ARMOUR)
add_library(_mindspore_armour_obj OBJECT ${MINDARMOUR_FILES})
add_dependencies(_mindspore_armour_obj generated_fbs_files)
target_link_libraries(_mindspore_armour_obj mindspore::flatbuffers) # ${gmp_LIB} ${gmpxx_LIB} ${ssl_LIB} ${crypto_LIB})
