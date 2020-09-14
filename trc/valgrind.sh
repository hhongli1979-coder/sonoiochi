#!/bin/bash
MYDIR=$(pwd)/..
pushd ../mindspore/lite/test/ut/src/runtime/kernel/arm
valgrind --leak-check=full ${MYDIR}/mindspore/lite/build/test/lite-test --gtest_filter="*Grad*:*NetworkTest*:TestSoftmaxCrossEntropyFp32*"
popd
