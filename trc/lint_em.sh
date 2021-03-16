#!/bin/bash
MYDIR=$(pwd)/..
pushd ../mindspore/lite/test/ut/src/runtime/kernel/arm
cpplint --linelength=120 --extensions=h,cc --filter=-build/header_guards,-build/c++11 --quiet ${MYDIR}/mindspore/lite/include/train_*  
cpplint --linelength=120 --extensions=h,cc --filter=-build/header_guards,-build/c++11 --quiet ${MYDIR}/mindspore/lite/include/train/*  
cpplint --linelength=120 --extensions=h,cc --filter=-build/header_guards,-build/c++11 --quiet ${MYDIR}/mindspore/lite/src/train/*  
cpplint --linelength=120 --extensions=h,cc --filter=-build/header_guards,-build/c++11 --quiet ${MYDIR}/mindspore/core/ops/grad/*
cpplint --linelength=120 --extensions=h,cc --filter=-build/header_guards,-build/c++11 --quiet ${MYDIR}/mindspore/lite/src/ops/*_grad_* 
cpplint --linelength=120 --extensions=h,cc --filter=-build/header_guards,-build/c++11 --quiet ${MYDIR}/mindspore/lite/src/runtime/kernel/arm/fp32_grad/* 
cpplint --linelength=120 --extensions=h,cc --filter=-build/header_guards,-build/c++11 --quiet ${MYDIR}/mindspore/lite/test/ut/src/runtime/kernel/arm/fp32_grad/* 
cpplint --linelength=120 --extensions=h,cc --recursive --filter=-build/header_guards,-build/c++11 --quiet ${MYDIR}/mindspore/lite/tools/benchmark_train/*
cpplint --linelength=120 --extensions=h,cpp --recursive --filter=-build/header_guards,-build/c++11 --quiet ${MYDIR}/trc/utils/*
cpplint --linelength=120 --extensions=h,cc --recursive --filter=-build/header_guards,-build/c++11 --quiet ${MYDIR}/mindspore/lite/examples/train_lenet/src/*
cpplint --linelength=120 --extensions=h,cc --filter=-build/header_guards,-build/c++11 --quiet ${MYDIR}/mindspore/lite/examples/transfer_learning/src/*
cpplint --linelength=120 --extensions=h,cpp --filter=-build/header_guards,-build/c++11 --quiet ${MYDIR}/mindspore/lite/java/java/app/src/main/native/runtime/train_session.cpp
popd
mdl -s markdownlint_mindspore.rb  ${MYDIR}/mindspore/lite/examples/*/*.md
mdl -s markdownlint_mindspore.rb  /home/emir/Work/Documentation/docs/tutorials/lite/source_en/*/*.md

pylint --rcfile=pylintrc ${MYDIR}/mindspore/lite/examples/train_lenet/model/*.py
pylint --rcfile=pylintrc ${MYDIR}/mindspore/lite/examples/export_models/models/*.py
pylint --rcfile=pylintrc ${MYDIR}/mindspore/lite/examples/transfer_learning/model/*.py

find ${MYDIR}/mindspore/lite/src -name '*.cmake' -o -name 'CMakeLists.txt' -o -name 'cmakelists.txt'|xargs -r cmakelint --filter=+convention/filename,+linelength,+package/consistency,+readability/logic,-readability/mixedcase,-readability/wonkycase,-syntax,+whitespace/eol,+whitespace/extra,+whitespace/indent,+whitespace/mismatch,+whitespace/newline,+whitespace/tabs --spaces=2 --linelength=120 --quiet
find ${MYDIR}/mindspore/lite/examples -name '*.cmake' -o -name 'CMakeLists.txt' -o -name 'cmakelists.txt'|xargs -r cmakelint --filter=+convention/filename,+linelength,+package/consistency,+readability/logic,-readability/mixedcase,-readability/wonkycase,-syntax,+whitespace/eol,+whitespace/extra,+whitespace/indent,+whitespace/mismatch,+whitespace/newline,+whitespace/tabs --spaces=2 --linelength=120 --quiet
find ${MYDIR}/mindspore/lite/tools -name '*.cmake' -o -name 'CMakeLists.txt' -o -name 'cmakelists.txt'|xargs -r cmakelint --filter=+convention/filename,+linelength,+package/consistency,+readability/logic,-readability/mixedcase,-readability/wonkycase,-syntax,+whitespace/eol,+whitespace/extra,+whitespace/indent,+whitespace/mismatch,+whitespace/newline,+whitespace/tabs --spaces=2 --linelength=120 --quiet
find ${MYDIR}/mindspore/lite/test -name '*.cmake' -o -name 'CMakeLists.txt' -o -name 'cmakelists.txt'|xargs -r cmakelint --filter=+convention/filename,+linelength,+package/consistency,+readability/logic,-readability/mixedcase,-readability/wonkycase,-syntax,+whitespace/eol,+whitespace/extra,+whitespace/indent,+whitespace/mismatch,+whitespace/newline,+whitespace/tabs --spaces=2 --linelength=120 --quiet
