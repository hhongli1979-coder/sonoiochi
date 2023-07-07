set(CONTROL_FLOW_SRC "")

set(CONTROL_FLOW_SRC
        ${CONTROL_FLOW_SRC}
        ${CMAKE_CURRENT_SOURCE_DIR}/control_flow_scheduler.cc
        ${CMAKE_CURRENT_SOURCE_DIR}/control_subgraph_creator.cc
        )

if(MSLITE_ENABLE_CONTROLFLOW)
    file(GLOB CONTROL_FLOW_KERNEL_SRC
            ${CMAKE_CURRENT_SOURCE_DIR}/kernel/*.cc
            )
    set(CONTROL_FLOW_SRC ${CONTROL_FLOW_SRC} ${CONTROL_FLOW_KERNEL_SRC})
endif()

if(MSLITE_ENABLE_MINDRT)
    set(CONTROL_FLOW_SRC ${CONTROL_FLOW_SRC}
            ${CMAKE_CURRENT_SOURCE_DIR}/control_actor_creator.cc
            )
    if(MSLITE_ENABLE_CONTROLFLOW)
        file(GLOB CONTROL_FLOW_ACTOR_SRC
                ${CMAKE_CURRENT_SOURCE_DIR}/actor/*.cc
                )
        set(CONTROL_FLOW_SRC ${CONTROL_FLOW_SRC} ${CONTROL_FLOW_ACTOR_SRC})
    endif()
endif()

add_library(control_flow_mid OBJECT ${CONTROL_FLOW_SRC})
add_dependencies(control_flow_mid fbs_src fbs_inner_src)
