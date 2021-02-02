
list=$(git diff --name-only upstream/master mindspore/lite)
cppcheck --force --enable=style --xml --inline-suppr --xml-version=2 ${list}
lizard -L 100 -C 50 ${list}
cpplint --linelength=120 --extensions=h,cc,c --filter=-build/header_guards,-build/c++11 --quiet ${list}
git grep -I -n $'\t' -- ${list}
echo "${list}" > tod_m.add