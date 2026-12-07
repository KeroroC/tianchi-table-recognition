# `ttr run` 退出码与失败明细

| 退出码 | 含义 |
| --- | --- |
| `0` | 本次请求完成。使用 `--allow-partial` 导出成功时，终端会显示实际导出的行数。 |
| `1` | 运行或导出出错。单独执行 `--stage stage1` 时，任一文档提取失败都会返回 `1`。执行 `--stage stage2 --no-export` 时，任一选中题目失败也会返回 `1`。 |
| `2` | 命令行参数解析失败。运行 `ttr run --help` 核对参数。 |
| `3` | 达到模型调用次数或估算费用上限。调整累计预算后，用原 `--run-id` 和 `--resume` 继续。 |
| `130` | 用户中断处理。用原 `--run-id` 和 `--resume` 可以继续。 |

阶段一按文档统计，阶段二按题目统计。默认的 `--stage all --no-export` 完成全流程后返回 `0`，需要根据报告中的失败题数判断各题情况。默认在 `work/runs/<run-id>/` 查看以下文件。指定 `--work-dir` 时，改在相应工作目录下查找。

- `run_meta.json` 中的 `stage1_errors` 按文档标识记录提取错误。`document_registry` 可用于定位对应的源文件。
- `results.json` 记录逐题状态和错误，`checkpoints.jsonl` 用于恢复已完成的题目。`health_report.md` 汇总失败题目和校验错误。
- 阶段二提示缺少缓存时，先用相同数据与提取配置完成阶段一，再对问答运行执行 `--stage stage2 --run-id <原运行 ID> --resume`。
