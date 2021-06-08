cd mindspore/lite/test/ut/src/runtime/kernel/arm
gdb --args ../../../../../../build/test/lite-test --gtest_filter=$1
cd -
