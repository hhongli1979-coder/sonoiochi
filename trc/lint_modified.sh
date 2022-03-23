git status | grep modified | awk '{print $2}' | xargs cpplint --linelength=120 --extensions=h,cc --filter=-build/header_guards,-build/c++11 --quiet
