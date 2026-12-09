# 文档预览与维护

## macOS / Linux

在仓库根目录使用 Python 3.11+ 和独立文档环境。装好后在浏览器打开 `http://127.0.0.1:8000`。

```sh
python3 -m venv .venv-docs
.venv-docs/bin/python -m pip install -r requirements-docs.txt
.venv-docs/bin/python -m mkdocs serve
```

远程 Linux 上保持环回监听，通过 `ssh -N -L 8000:127.0.0.1:8000 user@host` 从本机预览。站点未配置公开部署，输出目录是忽略的 `site/`。本审查分支的站点包含源码索引与公开验收摘要。带有历史证据的内部工作树应在受权限控制的环境构建。数学渲染使用浏览器从 jsDelivr 获取固定版本 MathJax，离线时保留 LaTeX 原文。Mermaid 由 Material 从 unpkg 加载。英文入口、中文技术页和双语搜索共用同一站点。

Material 功能参考 [Mermaid](https://squidfunk.github.io/mkdocs-material/reference/diagrams/) 和 [MathJax](https://squidfunk.github.io/mkdocs-material/reference/math/)。

## 校验与刷新

```sh
.venv-docs/bin/python -m unittest scripts.docs.workspace_test
.venv-docs/bin/python -m scripts.docs.check
.venv-docs/bin/python -m mkdocs build --strict
```

检查器核对路径、证据链接、任务引用、适用验收和提交树层面的架构新鲜度。工作区有未提交源码时会提示，页面仍引用已提交基线。MkDocs 检查站内锚点。外部 URL 不做批量网络探测。已有历史文件按原样保存。站点给历史目录链接生成文件索引，并修正已知的旧路径，详情见 [公开验收摘要](../evidence/review/robot-v04.md)。

机器人架构发生变化后，先提交相应源码，再从该 commit 重生图。安装 Graphviz 后执行以下命令。Mac 可用 Homebrew，Linux 可用系统包管理器。人工复核所有 Mermaid 图、调用入口和注册表，更新每张实际图的 `Source commit`。本地检查器验证静态档案，任务状态在 GitHub Issues 更新。

```sh
.venv-docs/bin/python -m scripts.docs.graph --rev <source-commit>
```

## GitHub Issues

[kkbo99/skill Issues](https://github.com/kkbo99/skill/issues) 是开发任务、进度和验收状态的唯一入口。本次切换由 [#1](https://github.com/kkbo99/skill/issues/1) 跟踪。[历史任务快照](TASKS.md) 保留原有阶段 ID 和验收证据。历史任务获得公开范围确认后，逐项创建或复用对应 Issue，并在技术文档里补充编号。

1. **开工** 在 Issue 中确认目标、依赖、验收条件及本轮范围。提交或 PR 使用 `Refs #编号`。架构变更在对应架构页链接 Issue，源代码导航与知识笔记在相关时补充同一链接。
2. **收尾** 在 Issue 最新进度评论记录状态、完成项、可公开的 commit 或 PR、测试命令及结果、验收证据、失败与下一步。结果或提交尚处于本地时，说明可用范围与限制。交接页引用同一 Issue。
3. **验收** 用一个 `status:` 标签标记当前状态，在进度评论记录原因与证据。开放状态包括 `Backlog`、`Todo`、`In Progress`、`Blocked` 和 `Awaiting Acceptance`。只有用户或审查者明确确认后才在 Issue 留下可追溯确认、标记 `Accepted` 并关闭。评审要求修改时继续在原 Issue 跟踪。
4. **公开边界** Issue 正文、评论、链接和附件均对外可见。禁止发布凭据、私有硬件资料、受限制资产和未经批准的原始研究记录。需保留的受保护证据放在有权限的存储中，公开评论只使用已审核的摘要。

使用 GitHub CLI 查看任务和提交已审核的进度评论。将 `ISSUE_NUMBER` 设为本轮关联编号，`public-progress.md` 为已审核的评论正文。

```sh
gh issue list --repo kkbo99/skill --state open
gh issue view "$ISSUE_NUMBER" --repo kkbo99/skill --comments
gh issue comment "$ISSUE_NUMBER" --repo kkbo99/skill --body-file public-progress.md
```
