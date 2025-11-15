# MindSpore贡献指南

[View English](./CONTRIBUTING.md)

<!-- TOC -->

- [MindSpore贡献指南](#mindspore贡献指南)
    - [代码贡献指南](#代码贡献指南)
        - [步骤1：签署贡献者许可协议](#步骤1：签署贡献者许可协议)
        - [步骤2：使用Fork-Pull开发模型提交代码](#步骤2：使用Fork-Pull开发模型提交代码)
        - [步骤3：代码合入要求](#步骤3：代码合入要求)
    - [编程规范](#编程规范)
        - [MindSpore Python编程规范](#MindSpore_Python编程规范)
        - [MindSpore C++编程规范](#MindSpore_C++编程规范)
        - [MindSpore 资料编写规范](#MindSpore_资料编写规范)
        - [MindSpore 测试用例规范](#MindSpore_测试用例规范)
    - [开发者贡献知识地图](#开发者贡献知识地图)
        - **开发**
          - [MindSpore 静态检查指南](#MindSpore_UT/ST本地执行指南)
          - [MindSpore UT/ST本地执行指南](#MindSpore_UT/ST本地执行指南)
          - [MindSpore ASAN使用指南](#MindSpore_ASAN使用指南)
        - **门禁**
          - [MindSpore 门禁指南](#MindSpore_门禁指南)
          - [MindSpore AI辅助代码检视](#MindSpore_AI辅助代码检视)
          - [MindSpore HUB（建设中）](#MindSpore_HUB)
        - **流程与规范**
          - [MindSpore issue处理指南](#MindSpore_issue处理指南)
          - [MindSpore 重构激励申报](#MindSpore_重构评审与激励)
          - [MindSpore 编程规范变更与评审](#MindSpore_编程规范变更与评审)
          - [MindSpore 三方依赖变更与评审](#MindSpore_三方依赖变更与评审)
        - **组织**
          - [MindSpore SIG概览](#MindSpore_SIG概览)
          - [MindSpore maintainer任命流程](#MindSpore_maintainer任命流程)
          - [MindSpore 社区实习](#MindSpore_社区实习)

<!-- /TOC -->

## 代码贡献指南

### 步骤1：签署贡献者许可协议

您需要完成《贡献者许可协议（CLA）》签署后，方可向MindSpore社区贡献代码。《贡献者许可协议（CLA）》签署指南参见[ICLA在线文件](https://www.mindspore.cn/icla)。

### 步骤2：使用Fork-Pull开发模型提交代码

MindSpore社区代码提交是基于 “Fork-Pull开发模型” 。基于源码构建MindSpore请参考[README_CN.md](README_CN.md)，安装发行版本MindSpore请参考[安装页面](https://www.mindspore.cn/install)。

- Fork MindSpore代码仓

    在提交代码至MindSpore项目之前，请确保已fork此项目到您自己的代码仓。MindSpore代码仓和您自己的代码仓之间可能会并行开发，请注意它们之间的一致性。

- 克隆远程代码仓

    如果您想将代码下载到本地计算机，请使用git方法：

    ```shell
    # 在Gitee上：
    git clone https://gitee.com/{insert_your_forked_repo}/mindspore.git
    git remote add upstream https://gitee.com/mindspore/mindspore.git
    ```

- 本地开发代码。

    为避免分支不一致，建议切换到新分支：

    ```shell
    git checkout -b {新分支名称} origin/master
    ```

- 将代码推送到远程代码仓（代码推送前应在本地执行静态检查，本节重点介绍git使用，因此此处不对静态检查工具的使用展开介绍，请见[MindSpore 静态检查指南](#MindSpore 静态检查指南)）。

    更新代码后，以正式的方式推送更新：

    ```shell
    git add .
    git status # 查看更新状态。
    git commit -m "你的commit标题"
    git commit -s --amend # 添加commit的具体描述。
    git push origin {新分支名称}
    ```

- 向MindSpore代码仓创建拉取请求（pull request）。成功创建PR后，Jenkins CI将自动设置，进行构建测试。


### 步骤3：代码合入要求

本地静态检查、白盒测试、本地UT/ST用例自验、pull request规范检查、代码检视、代码合入；

- 本地静态检查：在开发过程中，建议使用pre-push功能进行本地代码自检，可以在本地进行类似CI门禁上Code Check阶段的代码扫描，提高上库时跑门禁的成功率。使用方法请参见[pre-push快速指引](scripts/pre_commit/README_CN.md)。
- 白盒测试：
- 本地UT/ST用例自验：
- Pull request规范检查：
- 代码检视：联系Maintainer进行代码审查。
- 代码合入：


## 编程规范

### MindSpore Python编程规范

MindSpore社区使用[Python PEP 8 编码风格](https://pep8.org/)。建议在IDE中安装以下插件，用于检查代码格式（需要补充工具版本）：[CodeSpell](https://github.com/codespell-project/codespell)、[Lizard](http://www.lizard.ws)、[ShellCheck](https://github.com/koalaman/shellcheck)和[PyLint](https://pylint.org)。

详细Python编程规范请见 [MindSpore Python编程规范指导手册]()。

### MindSpore C++编程规范

MindSpore社区使用 [谷歌C++编码风格](http://google.github.io/styleguide/cppguide.html)。建议在IDE中安装以下插件，用于检查代码格式：[CppLint](https://github.com/cpplint/cpplint)、[CppCheck](http://cppcheck.sourceforge.net)、[CMakeLint](https://github.com/cmake-lint/cmake-lint)、[CodeSpell](https://github.com/codespell-project/codespell)、[Lizard](http://www.lizard.ws)、[ShellCheck](https://github.com/koalaman/shellcheck)。

详细C++编程规范请见 [MindSpore Python编程规范指导手册](https://gitee.com/mindspore/community/blob/master/guidelines/c_plus_plus_programming_specification_zh_cn.md)。

### MindSpore 资料编写规范

@wangting

### MindSpore 测试用例规范

MindSpore社区使用Python单元测试框架[pytest](http://www.pytest.org/en/latest/)和C++单元测试框架[Google Test Primer](https://github.com/google/googletest/blob/master/docs/primer.md)。注释名称需反映测试用例的设计意图。

- 注释
- arg_marks
- 断言检查

## 开发者贡献知识地图

### MindSpore SIG概览

xxx

### MindSpore 静态检查指南

xxx

### MindSpore UT/ST本地执行指南

xxx

### MindSpore issue处理指南

xxx

### MindSpore 门禁指南

xxx

### MindSpore maintainer任命流程

xxx
