# 复现与文件说明

在原服务器同级工作树内执行。需要历史 V1 分区和归档特征、V2 和 V3 冻结读出器、V4 扫描缓存、V6 A1 检查点、V8 原始摘要及本机源验证缓存。v8.env 继承 CUDA 环境。原工作树的位置须与历史配置一致。依赖版本见 configs/v8/environment.json。不得把患者资料或模型放入版本库。

```bash
bash scripts/run_followup.sh
```

该入口先核验冻结文件、输入摘要、基准及可见性单测。先在第一个外折的种子 17 运行，然后两个进程分别处理两张卡的独立清单。主回放和固定付费复核分别缓存。校验不一致时拒绝复用。中断后再次执行可复用完整折。新协议应当使用新的结果目录，避免覆盖旧记录。CPU 校验独立运行，最后验算表格、生成图和打包。

完整回归测试

```bash
source v8.env
export R8="$PWD/../RSI_L_TSC_v8/results/v8"
python -m unittest discover -s tests
python -m unittest decision_v2.test_readers decision_v3.test_decision_math decision_v3.test_pipeline decision_v5.tests
for t in v4 v6 v7 v8 v8_followup
do
    python -m unittest discover -s "tests/$t"
done
```

工作树的 results/v8_followup 包含运行日志、私有缓存、17 张聚合表、审计和 v8_followup_aggregate.zip。图位于 figures/v8_followup。Git 跟踪 reports/v8_followup/tables 的聚合副本。压缩包按项目根目录保留相对路径。解压后从 reports/v8_followup/FINAL_REPORT.md 开始阅读。

|表|用途|
|---|---|
|primary、rank_replication|主检验和事后复核的两组多重校正、最小和最大医院均值、院间标准差、删一院敏感性、患者汇总|
|policies|20 种配置或事后参照的中心等权及五院分别统计。BF 表示采用盲选继续决定与反馈排序，FB 反向组合。c 表示源验证截距，matched 表示三动作重排，slots 和 equal 表示两种重心化，plus 和 minus 是压力检查。|
|confirm_effects、confirm_centers|源确认各指标及分院区间。fee_bias 是收费赢家预测减实际收益，changed 是与 F 不同的动作占比。|
|verify_effects、verify_centers、panels、centering|扰动诊断、重抽删除组合、双付费排序翻转和标准差。shared 表示共享窗口，full 表示原中心化下的独立配对。|
|seeds、coverage、folds、visibility|各种子汇总、患者覆盖、每折样本与标定、显存统计和 CPU 重算检查。folds 中静态值 0、1、2 分别为 OCT、阴道镜、停止。|
|transitions|四个互斥方向的发生占比和净贡献，分母为全体可用状态的患者等权汇总。|
|rank_centers、allocation|固定每个状态的支付决定后，分院比较及分配与匹配的加和分解。support 含有可实际重排的状态权重。|
|reader_terms|普通和阳性加权损失的方向项、曲率项和收费后净变化，含阳性比例标准化敏感性。|
