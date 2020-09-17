#define upstream (only if not defined)
git remote add upstream https://gitee.com/mindspore/mindspore.git
#####################
git branch -D export
git pull upstream master
git diff -u --binary upstream/master -- mindspore/lite > export.diff
git checkout -b export upstream/master
git apply --binary export.diff
git add mindspore/lite/src mindspore/lite/test mindspore/lite/include mindspore/lite/nnacl
# audit what added or removed
git diff --compact-summary upstream/master | grep "new\|gone"
git commit -a 
git push --force origin master

# fix and commit with:
git commit -a --amend

#apply fixes to tod

git diff -u tod > tod.diff
git checkout tod
git apply tod.diff

# https://gitee.com/mindspore/mindspore/issues/I1PMAL

#issues:
# if change in submodule:
# git submodule update
