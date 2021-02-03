if [ "$1" = "pr" ]; then
 git fetch upstream master
 repo=upstream/master
else
 git fetch origin tod
 repo=origin/tod
fi
list=$(git diff --name-only ${repo} mindspore/lite)
cppcheck --quiet --force --enable=style --xml --inline-suppr --xml-version=2  $(ls ${list} | grep -v '**/*\.sh$') 
lizard -L 100 -C 50 -w ${list}
cpplint --linelength=120 --extensions=h,cc,c --filter=-build/header_guards,-build/c++11 --quiet ${list}
git grep -I -n $'\t' -- ${list}
codespell ${list}
if [ "$1" = "pr" ]; then
 echo "${list}" > tod_m.add
fi