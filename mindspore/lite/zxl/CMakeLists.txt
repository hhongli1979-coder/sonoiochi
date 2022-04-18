add_custom_command(OUTPUT hello.txt
        COMMENT "@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@1"
        COMMAND touch hello.txt
        DEPENDS hello.txt
        )
add_custom_target(Task ALL DEPENDS hello.txt)
#add_dependencies(mindspore-lite_static Task)