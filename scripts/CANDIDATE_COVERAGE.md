# 固定2B：动态候选与完整两路Top-25并集对照

2026-12-01。实现已完成本地CPU测试，服务器准备、GPU工程Pilot和2k结果尚未产生。收益门在查看本轮结果前固定：全2k Top1增加至少2个百分点且配对双侧精确p<.05，平均精排耗时不超过对照2倍，才进入独立确认。原2k重复使用，统计仅描述性；无自动晋升、扩训或正式50k推理。

## 固定协议

- 当前微调2B checkpoint-500；100-query Pilot embedding既有召回，不重建索引。
- control：已完成文本消融中的raw候选，路由决定已冻结，不重新拟合。
- union25：两路各Top-25按商品ID去重，最多50个。核对完整Top25缓存与原始召回一致，并逐query断言control是其子集；不静默补位或改成第三种候选定义。
- 两组均按item_id字符串稳定排序，原始文本、图片、帧、instruction、batch4、512、max_length10240及模型不变。排序可能改变batch组成，因此主效应只比较本轮新打分的两组；报告旧缓存与新control、两组共同商品的分数漂移。
- 固定2k及原1000/1000划分。构造函数不接收标签；标签只用于既有基线核验和结果/覆盖统计。
- 所有依赖、源数据、源计划、4000个召回结果哈希、模型根目录全部文件及新候选/分片均冻结。冻结推理脚本不改。

## 1. 从Git同步新增入口

在服务器执行；`/bin/cp -f`绕过交互式cp覆盖提示。仅复制本轮新增文件，不整目录覆盖旧脚本。

```bash
git -C /code/ecommerce-retrieval-source pull --ff-only
cd /code/ecommerce-retrieval
for name in candidate_coverage_common.py prepare_candidate_coverage.py run_candidate_coverage.py compare_candidate_coverage.py; do
  /bin/cp -f "/code/ecommerce-retrieval-source/scripts/$name" "scripts/$name"
done
conda activate ecom-infer
python -u scripts/prepare_candidate_coverage.py --gpus 1,2,3,4,5,6,7
```

默认新目录 `artifacts/train_v0/candidate_coverage_v1` 必须不存在。CPU准备会读冻结源文件并校验模型哈希，输出plan.json、coverage_report.json、split.json、candidate_differences.jsonl以及candidates/、shards/。覆盖按实际构造重算，不能把历史75.95%作为强制通过条件。准备失败时先检查日志，不删除旧证据。

## 2. 启动两组100条工程Pilot及七卡2k

```bash
mkdir -p artifacts/train_v0/candidate_coverage_logs
nohup python -u scripts/run_candidate_coverage.py \
  --gpus 1,2,3,4,5,6,7 \
  > artifacts/train_v0/candidate_coverage_logs/launcher.log 2>&1 &
```

入口先检查卡空闲（>1GiB占用即拒绝）；在首卡对同一100条query做两组全局工程Pilot，核对完整输入、有限分数、无截断和环境/模型协议，再开始全量。每worker也先100条检查，然后完成所在分片的两组推理。worker Pilot结果会在同一组的full中复用；两组之间不复用分数。

若GPU0也确认空闲，prepare和run均可用 `--gpus 0,1,2,3,4,5,6,7`。卡数固定，不能在同一计划中从7改8。可换同数量的空闲物理卡，实际选择保存于run_attempts.json。

进度：

```bash
tail -f artifacts/train_v0/candidate_coverage_logs/launcher.log
# 看到worker full启动后再执行：
tail -n 3 artifacts/train_v0/candidate_coverage_v1/logs/*_worker_*_full.log
```

worker full日志尚不存在时，先看总日志及 `logs/control_pilot.log`、`logs/union25_pilot.log`。launcher显示“full: 286”仅表示阶段启动，不能当作完成数。

遇到失败保留日志，定位后可在同一冻结计划、同卡数下重新执行run，推理入口只复用相同配置且候选匹配的已有结果；每次尝试的实际墙钟及是否复用结果分别记录。已经生成comparison.json则拒绝重复run，使用report入口复核。

## 3. 查看结果

run完成后自动汇总：

```bash
cat artifacts/train_v0/candidate_coverage_v1/comparison.json
cat artifacts/train_v0/candidate_coverage_v1/attribution.json
cat artifacts/train_v0/candidate_coverage_v1/drift.json
```

- comparison.json：全2k及原两半Top1/Top3配对、两组覆盖率、命中条件准确率、候选数与耗时均值/P50/P95/P99、峰值显存及预注册门槛判定。
- attribution.json：新增覆盖的真值排第1、2–3、4及以后数量；原正确变错数量，胜出干扰商品属于新增候选还是已有候选。
- drift.json：旧缓存vs本轮control、两组共同商品的分数差分布。缓存准确率漂移在comparison各分组中。
- paired_cases.jsonl：逐query归因；两组完整预测分别在control/和union25/。
- run_attempts.json：每次启动的实测墙钟，包含模型加载、工程Pilot、worker推理和结束校验；不含CPU prepare与报告。失败/续跑分开记录，不能把续跑时间称为全新完整运行时间。

单query耗时仅含图像/帧I/O、预处理、逐候选打分与排序，不含模型加载或召回；报告不把单卡串行估计当作多卡剩余时间。

无GPU重新汇总（要求所有worker输出完整）：

```bash
python scripts/compare_candidate_coverage.py
```

新输出路径须在三个入口一致使用 `--output-dir`。门槛通过也仅表示进入新的独立item-disjoint确认集，不能据此替换正式提交；独立确认集的抽样与隔离尚未实现。
