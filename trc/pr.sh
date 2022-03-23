#define upstream (only if not defined)
git remote add upstream https://gitee.com/mindspore/mindspore.git
#####################
#create/reuse tod_m branch (based on tod)
git branch tod_m
git checkout tod_m
# run mini_ci
trc/ci.sh
git branch -D export
git pull upstream master
#fix and test
git commit -a
# clang format changed files
./trc/clang.sh
git commit -a #check that only relevant file changed.
git diff -u --binary upstream/master -- mindspore/lite > export.diff
#share with others if needed
git push origin tod_m

# transfer to export !
git checkout -b export upstream/master
git apply --binary export.diff
git add mindspore/lite/src mindspore/lite/test mindspore/lite/include mindspore/lite/nnacl mindspore/lite/tools mindspore/lite/examples
# audit what added or removed
#git ls-files -o -x '**/*\.bin' -x '**/build/**' -x '**/*\.o' -x '**/*.txt' -x 'trc/**' | grep '**/*\.c$\|**/*\.cc$\|**/*\.h$|**/*\.sh$'
# add the files
git add $(cat tod_m.add)
git commit -a 
git push --force origin export

# fix and commit with:
git commit -a --amend
git push --force origin export

#apply fixes back to tod_m

git diff -u tod_m -- mindspore/lite > tod_m.diff
rm `git checkout tod_m 2>&1 | grep -E '^\s'`
git checkout tod_m
git apply tod_m.diff

#merge back to tod
git checkout tod
git merge tod_m
git commit -a

git ls-files -o -x '**/*\.bin' -x '**/build/**' -x '**/*\.o' -x '**/*.txt' -x 'trc/**' | grep '**/*\.c$\|**/*\.cc$\|**/*\.h$|**/*\.sh$'

# https://gitee.com/mindspore/mindspore/issues/I1PMAL

# username : yonibaehr_admin
# passwrod : yoni1964

#issues:
# if change in submodule:
## rm -rf <path to moduel
## git submodule update
# to see pr.sh file
git show tod:trc/pr.sh
