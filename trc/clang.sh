clang-format -i `git diff --name-only upstream/master | grep '**\.cc$' `
clang-format -i `git diff --name-only upstream/master | grep '**\.c$' `
clang-format -i `git diff --name-only upstream/master | grep '**\.h$' `

