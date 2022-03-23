branch=`git branch --show-current`
if [ "$1" = "pr" ]; then
 repo=upstream/master
else
 repo=origin/${branch}
fi
list="$(git diff --name-only ${repo} mindspore/lite) "
list+="$(git diff --name-only ${repo} mindspore/core) "
list+="$(git diff --name-only ${repo} mindspore/ccsrc) "
list+="$(git diff --name-only ${repo} include/api)"
if [ -z "${list// }" ]; then
  echo "not change in files"
  exit 0
fi
echo "=====CLANG========="
clang-format --verbose -i $(ls ${list} | grep '**/*\.cc$\|**/*\.c$\|**/*\.h$\|**/*\.cpp$')
echo "=====CPPCHECK=========="
cppcheck --quiet --force --enable=style --xml --inline-suppr --xml-version=2  $(ls ${list} | grep '**/*\.cc$\|**/*\.cpp$') 
echo "=====LIZARD=========="
lizard -L 100 -C 19 -w ${list}
echo "=====CPPLINT========="
cpplint --linelength=120 --extensions=h,cc,c --filter=-build/header_guards,-build/c++11 --quiet \
--exclude="mindspore/lite/src/ops/ops_def.cc" ${list}
echo "=====CMAKELINT========"
cmakelint --filter=+convention/filename,+linelength,+package/consistency,+readability/logic,-readability/mixedcase,\
-readability/wonkycase,-syntax,+whitespace/eol,+whitespace/extra,+whitespace/indent\
,+whitespace/mismatch,+whitespace/newline,+whitespace/tabs \
--spaces=2 --linelength=120 --quiet $(ls ${list} | grep  '**/CMakeLists.txt\|**/*\.cmake') 
echo "======SHELLCHECK======="
shellcheck --severity=warning --exclude=SC2086,SC1090,SC1091,SC2155,SC2164,SC1003 --format=tty $(ls ${list} | grep '**/*\.sh$')
echo "======TABTEST======"
git grep -I -n $'\t' -- ${list}
echo "=======CODESPELL===="
codespell ${list}
echo "=======PYLINT====="
pylist=$(ls ${list} | grep '**/*\.py$') 
if [ ! -z "${pylist// }" ]; then
  pylint --rcfile=trc/pylintrc -j 4 --output-format=parseable ${pylist}
fi
echo "===== GIT ====="
grep "<<< HEAD" ${list}
echo "======OTHER====="
pcregrep -M -H -n '\{[\n\r]{2,}.*\{$' ${list}
if [ "$1" = "pr" ]; then
 echo "${list}" > ${branch}.add
fi
