file(GLOB_RECURSE _LLM_BOOST_SRC_FILES RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
    "llm_boost_binder.cc"
    "utils.cc"
)

set_property(SOURCE ${_LLM_BOOST_SRC_FILES} PROPERTY COMPILE_DEFINITIONS
                SUBMODULE_ID=mindspore::SubModuleId::SM_LLM_BOOST)


add_library(_mindspore_pipeline_llm_boost_obj OBJECT ${_LLM_BOOST_SRC_FILES})
