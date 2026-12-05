# PR #28 评审修订与验证（2026-12-04）

针对 [2026-12-01 的评审](https://github.com/A1motoro/gabey/pull/28#pullrequestreview-6132686313)，在 `a78f2d782508348b64139cc32226ae0a42343319` 的干净独立 worktree 上修订。评审没有提出明确的接口或模型正确性阻断，暂未批准的原因是测试未复现且没有 CI。

## 修订

- 已有最终分片先查询远端大小，只有字节数完全相同才跳过。空文件、截短、过长分片进入原有哈希分块下载流程，成功后原子替换；下载失败保留原文件及 `.part`，不会误报完成。
- 新增 6 个回归用例，覆盖不存在、空、截短、过长、完整分片和修复下载失败。下载器专题验证为 **17 passed**。
- 新增 GitHub Actions `Tests / pytest`，对目标为 main 的 PR 和 main/本 PR 分支推送运行 Windows + Python 3.11 的完整回归，安装 CPU PyTorch 与 WOMD 可选依赖，上传 JUnit 结果。工作流不下载原始 WOMD，也不需要凭据或 GPU；是否作为合并必选检查仍由仓库管理员设置。
- 原实验 `validation_checks.json` 的 **614 passed** 保留为历史证据；发布版 **619 passed、2 skipped** 单独注明。本次完整结果统一为 **625 passed、2 skipped**。历史模型、曲线、数据和实验校验文件保持字节一致。

大小检查仅证明文件长度，不能证明同长度内容未损坏；提取阶段继续默认验证 TFRecord CRC32C。修订未改 `pbs.eval`、`pbs.systems`、默认权重或预测接口，训练辅助脚本继续消费已有评估契约。

## 本次完整回归

结果：**625 passed、2 skipped、0 failed、0 errors，86.38 秒**。机器可读的环境、跳过原因、源码 SHA256 和 JUnit 汇总见 [验证 JSON](pr28_review_validation.json)。Python 3.11.3、PyTorch 2.11.0+cu128；中断恢复测试显式在 CPU 上执行。

安装项目及依赖后的通用复现命令：

```powershell
python -m pip install -e ".[dev,womd]"
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
$env:PYTHONPATH = Join-Path (Get-Location) 'src'
python -m pytest -q -rs --junitxml=outputs/logs/pr28_review_pytest.xml
```

本机复用已有 CUDA site-packages，通过已安装的 base Python 启动（该机器的 venv 可执行文件被 Windows 保护目录限制），`PYTHONPATH` 中当前 worktree 的 `src` 优先，保证测试的是本修订源码。

两项跳过均为外部课程 toy CSV 缺失：`tests/test_data.py` 中的 `test_load_toy_excludes_ego_and_uses_the_file_stem_as_id` 与 `test_load_toy_ego_returns_the_ego_clip`。相关 loader 合成测试正常执行，没有跳过训练恢复、模型加载或证据哈希检查。

`ruff check waymo/womd_dl.py tests/test_waymo_downloader.py` 与 `git diff --check` 通过。完整套件包含发布模型推理、验证集选种子、全部已提交实验证据 SHA256 核对和训练恢复一致性验证。本次不重复百万窗口训练、全量原始数据提取或完整闭环实验矩阵，历史实验数据不作为新的复跑结果。GitHub CI 的实际结论以该提交的 check run 为准；本机通过不代替同学的独立复审或批准。
