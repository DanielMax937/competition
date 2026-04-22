# AI4S 赛事初始化项目

这是根据“第四届世界科学智能大赛 - 电力市场交易赛道：储能电站收益优化”页面描述创建的项目骨架，使用 `uv` 作为项目入口和依赖管理习惯。

## 赛题要点

- 目标：预测次日 24 小时实时电价（15 分钟粒度，共 96 点），并生成储能充放电策略。
- 提交文件：`output.csv`
- 提交列：`times`、`实时价格`、`power`
- 时间粒度：北京时间，15 分钟间隔
- 评测：按天计算收益，最终取测试集日收益平均值

## 当前项目结构

- `src/ai4s_storage_bidding/`：核心代码
- `scripts/`：辅助脚本
- `data/`：本地数据目录占位
- `submissions/`：导出结果目录占位

## 约定

- 默认使用 Python。
- 先把数据整理成统一格式，再接入模型和策略逻辑。
- `power` 的符号约定后续建议以官方 baseline 或团队内部约定为准，当前先保留为可配置项。

## 下一步

1. 放入赛题数据。
2. 编写电价预测模型。
3. 编写储能策略生成器。
4. 导出符合要求的 `output.csv`。

## 运行方式

- 直接用 `uv` 启动：`uv run ai4s-run --train-feature ... --train-label ... --test-feature ... --output output.csv`
- 只跑单测：`python -m unittest discover -s tests`
