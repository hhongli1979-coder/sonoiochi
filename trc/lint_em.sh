#!/bin/bash
MYDIR=$(pwd)/..
pushd ../mindspore/lite/test/ut/src/runtime/kernel/arm
cpplint --linelength=120 --extensions=h,cc ${MYDIR}/mindspore/lite/src/train/*  | grep '\['
# cpplint --linelength=120 --extensions=h,cc ${MYDIR}/mindspore/lite/nnacl/fp32_grad/* | grep '\['
cpplint --linelength=120 --extensions=h,cc ${MYDIR}/mindspore/lite/src/ops/*_grad_* | grep '\['
cpplint --linelength=120 --extensions=h,cc ${MYDIR}/mindspore/lite/src/runtime/kernel/arm/fp32_grad/* | grep '\['
cpplint --linelength=120 --extensions=h,cc ${MYDIR}/mindspore/lite/test/ut/src/runtime/kernel/arm/fp32_grad/* | grep '\['
#cppcheck --language=c++ ${MYDIR}/mindspore/lite/src/train/*
#cppcheck --language=c++ ${MYDIR}/mindspore/lite/src/runtime/kernel/arm/fp32_grad/*
popd
