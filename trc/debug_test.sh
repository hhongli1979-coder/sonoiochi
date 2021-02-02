workspaceFolder=`git  rev-parse --show-toplevel`
program=${workspaceFolder}/mindspore/lite/build/test/lite-test
pushd ${workspaceFolder}/mindspore/lite/test/ut/src/runtime/kernel/arm
gdb --args ${program} --gtest_filter='*Grad*'
popd
