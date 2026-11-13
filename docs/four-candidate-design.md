# 四套可公平比较的模型方案(论文来源版)

**状态标签**:`[已核对]` 已在 PDF 中查到;`[拟定]` 我们的设计,未验证;`[未获得]` 数据尚无;`[未运行]` 实验没跑过;`[假设]` 示意数字。
**页码**:均为 PDF 页码(非论文印刷页码)。论文没写的版本一律写"未披露"。
**规格来源**:`sandbox-nn-candidate-spec.docx`(标题 v1.4)。你给的微信路径系统不允许我读取,我读的是 Downloads 与 WorkBuddy 目录里同名文件(两份逐字相同)。请确认它就是你上传的 "(2)" 版。

---

## 0. 先说结论

| 论文 | 能否作为候选 | 理由 |
|---|---|---|
| Generative Brand Choice | **能(改造)**,候选 A | 用微调 LLM 把文本描述映射到数值,能处理没见过的品牌。需要把目标从"效用 δ"改成"购买率的 logit"。 |
| Image-Based Similarity | **能(改造)**,候选 B | 图像嵌入 + 相似案例检索 + CatBoost,只需上市时的素材和历史标签。需要把目标从"季末总销量"改成"购买率"。 |
| Using LLMs for Market Research | **能(降级改造)**,候选 C | 论文用微调 GPT 模仿问卷作答。我们没有个人问卷,只有聚合计数,需要把计数还原成逐条作答样本。 |
| Demand Estimation with Text and Image Data | **不能按原任务实现** | 缺选择集和替代模式数据(见 §0.1)。只保留"嵌入 + PCA + logit"作参照基线,不作候选。 |
| Twin-2K-500 | **替代候选 D(降级改造)** | 它是数据集加 LLM 数字孪生基线,缺个人级问卷(见 §0.2)。 |
| Visual Uniqueness (Airbnb) | 不作候选 | 它是图像特征提取器,不是预测模型。可作为 B 的可选特征消融。 |

### 0.1 Demand Estimation 缺什么
- 原任务是用 mixed logit 估计**替代模式(substitution patterns)**。方法是图像/文本嵌入 → PCA → 混合 logit 的随机系数(第 2 页、第 5–6 页;Table 1 第 12 页)。
- 它靠**选择集 + 第二选择**验证(第 9–12 页),另用 Amazon 40 个品类做应用(第 3 页)。
- 我们的标签是"单个概念在一条曝光上的购买/未购买计数"。缺三样东西:
  1. 每次曝光时消费者面对的竞品选择集。
  2. 同一市场内多产品的份额,或第二选择数据。
  3. 对竞品可得性或排序的外生变化。
- 没有这些,随机系数无从识别。去掉替代模式,剩下的只是"嵌入 + PCA + 二元 logit"。这不是该论文的贡献,所以只作基线。

### 0.2 为什么 D 选 Twin-2K,以及它的缺口
- Twin-2K 的做法是:把一个人 500 多个问题的答案写成 persona 文本,让 GPT-4.1-mini 预测其他答案。准确率 71.72%,真人重测 81.72%,随机 59.17%(Table 2,第 7 页)。
- 它的 wave 3 含一项定价研究:40 个产品、随机价格、购买决策(第 3 页),与我们的任务最近。
- 缺口:我们没有每个消费者的个人答卷。persona 只能用**群体描述**构造,保真度远低于论文。
- 论文自己报告了失真:数字孪生更"理性"(sunk cost 反向、Allais、疫苗拒绝率 4.0% 对真人约 45%,第 7–8 页)。500 条样本微调反而更差:69.61% 对 71.72%(Table 2)。
- 规格 §1 引用的 Stromberg et al. 也说 LLM 会高估考虑与购买阶段。所以 D 必须过校准,并单独报告校准前后。

---

## 1. 统一任务定义(以 v1.4 为准,逐项核对)

| 项 | spec 原文位置与内容 | 本方案处理 |
|---|---|---|
| 记录粒度 | §4.1/§4.3:concept × company × market × segment × arm × channel × window,**不预聚合** | 四个模型都在这个粒度上预测 |
| 分母 n | §4.1:曝光数,**按曝光送达(impression delivery)计数** | 同 spec |
| 分子 y | §4.1:曝光后 ≤14 天内的购买数;窗口是字段,改窗口=新数据版本 | 窗口固定 14 天 |
| 标签 | r = y / n | 同 spec |
| 输出 | 每条记录一个 r̂ ∈ (0,1) | 四个模型都输出这个 |
| 随机化单位 | §4.1:曝光级或用户级,每行声明;用户级单独报告 | 若 `randomization_unit` 不同,分开评估 `[未获得]` |
| 重复曝光 | §4.1.1:均值不变,只影响方差;beta-binomial 的 ρ 或 ICC=0.05 | 只用于区间与检验,不进入点预测 |
| 丢弃行 | §4.6:仅"归因窗口不完整或随机化被破坏"才丢,低 n 行保留 | 同 spec |
| 输入时点 | §4.2.3:关系字段 `as_of` ≤ 上市日;事后信息一律算泄漏(§4.2.6) | 同 spec |

**本次对 spec 的两处改动(需你确认)**
1. spec §4.2.5 把 `concept_image` 标为"后续扩展、v1 不用"。你要求纳入 TikTok 素材,所以要把它升为可选字段。四个模型共用同一批素材。
2. spec 只列了一个神经网络候选。这里四个候选都来自论文,spec 的神经网络不在四个之中。我建议把它当作内部参照基线之一(见 §5.5)。

---

## 2. 四个候选

### 2.1 汇报用对比表

| | **A. 微调 LLM 文本回归** | **B. 相似案例检索 + 梯度提升** | **C. 微调 GPT 作答模拟** | **D. LLM 群体 persona 模拟 + 校准** |
|---|---|---|---|---|
| **论文来源** | Generative Brand Choice(Lee, 2025) | Image-Based Similarity for Demand Forecasting(Agrawal et al.) | Using LLMs for Market Research(Brand, Israeli, Ngwe, 2026) | Twin-2K-500(Toubia et al., 2025)。替代 Demand Estimation |
| **原论文底座** | 主实验"微调 Llama"(**版本未披露**,第 16–17 页);未微调对照 Llama 2 70B(第 16 页);机制消融 Mistral-7B-Instruct-v0.1(第 29 页);品牌/邮编描述由 GPT-4 生成(第 9 页,快照未披露);嵌入对照 text-embedding-3-small(第 50 页,附录示例) | FashionCLIP 出 512 维图像嵌入(第 18 页,checkpoint **未披露**);CatBoost(第 9 页,版本**未披露**);另有自编码器版 ACHM(第 16 页)、ViLT(第 14 页) | gpt-3.5-turbo-0125(第 10 页脚注 2,第 11 页);试点用 text-davinci-003(第 10、15 页);微调用 OpenAI 默认超参(第 20 页脚注 12) | GPT-4.1-mini 为主,另测 GPT-4.1、Gemini-flash2.5(Table 2,第 7 页;具体快照**未披露**) |
| **原论文任务** | 用 2022 年 Numerator 能量饮料数据估计邮编级品牌效用 δ,再让 LLM 从文本预测**没见过的品牌**的 δ(第 8、14 页)。测试集 MSE:微调 LLM 1.61,属性模型 1.64,文本嵌入 2.16(Table 2,第 17 页) | 欧洲时装零售商新品**季度总销量**预测。MdAPE 46.09→41.99,RMSE 519.18→476.41(Table 7,第 19 页) | 用 conjoint 估计属性支付意愿(WTP),用人类问卷微调 GPT 后外推到同品类新属性(第 19–20 页) | 用个人 500 题答案构造 persona,预测其留出题目的答案(第 7 页) |
| **我们怎么改造** | `[拟定]` 目标改为经收缩的 logit(r):logit((y+0.5)/(n+1))。统一字段写成文本提示,LoRA 微调,输出 logit 数字,再做 sigmoid。底座换成能处理目标市场语言的开源指令模型,**具体型号待选型锁定** | `[拟定]` 对每个概念的关键帧取图像嵌入,在**当时可用的历史概念**里取 top-k 相似,线性组合其购买率,作为一个特征交给 CatBoost。损失改为带权 Logloss。检索只用训练分区 | `[拟定]` 把每条聚合行还原成若干条"买/不买"作答样本(带 persona 与上下文),微调后读取"买"的概率。基座需选当前可微调的托管模型,gpt-3.5-turbo-0125 是否仍可用**未核实** | `[拟定]` 用群体描述构造 persona,不微调,零样本/少样本问"14 天内会买吗",取 P(买),再用校准集做单调校准 |
| **统一输入如何进入模型** | 全部字段转成结构化文本;关键帧另用共享的描述文本(一次生成,四模型共用) | 数值与类别字段直接进 CatBoost;文本嵌入、图像嵌入(PCA 降维)进 CatBoost;相似案例得分另作一列 | 同 A 的文本化,外加"消费者作答"格式 | 只能以文本进入,数值字段写成自然语言 |
| **统一输出如何生成** | LoRA 模型生成 logit 数字 → sigmoid → r̂ | CatBoost 输出概率 → r̂ | 读首个 token 的"买"概率(需 logprobs);没有则重复采样取频率 | 读"买"概率 → 校准 → r̂ |
| **数据依赖** | 训练行要足够多才能微调。论文用 3,000 个邮编、46.5 万人(第 8 页);**我们的行数 `[未获得]`** | 需要历史概念的标签与素材;检索池要有足够多相似案例 | 需要大量行才能还原出足够样本;要有微调 API 权限与数据合规许可 `[未获得]` | 不需训练数据,但需校准集;需要群体描述 |
| **主要风险** | 小数据易过拟合;数字输出精度有限;公司、市场差异依赖文本表达 | 相似案例来自**不同公司/市场**,历史购买率里混着公司效应;跨公司迁移弱 | 原论文是**问卷作答**,不是真实 14 天购买;还原样本人为加噪;API 不支持行权重,与"按曝光加权"指标不一致 | LLM 高估购买意愿(规格 §1 引 Stromberg);论文自己显示孪生偏理性;校准后只剩排序信息 |
| **成本** | 中高:每个折叠都要 GPU 微调,五类留出 × 多种子 | 低到中:嵌入缓存一次;CatBoost 训练便宜 | 中:按 token 计费。论文时点价格 gpt-3.5 输入 $0.50/输出 $1.50 每百万 token,微调更贵(第 11 页脚注 3);**当前价格未核实** | 低:只有推理与校准 |
| **实施难度** | 高 | 中 | 中(有 logprobs 时);否则偏高 | 低 |

### 2.2 与论文底座的差别(汇总)
- A:论文 Table 4 显示,**LoRA + 沿用预训练输出头**效果最好,冻结嵌入后从头学输出头最差(第 29–30、33 页)。我们沿用这个思路,但不照搬 Mistral-7B-Instruct-v0.1,因为它对中文类市场语言的能力未经验证。
- B:论文只在**时装**上测试。我们的品类若不是时装,FashionCLIP 不一定合适 `[未运行]`。需要用通用图文模型对照。
- C:论文微调数据来自**同品类同人群的真人问卷**(Study 1A→1B、2A→2B,第 20 页),不是销售数据。
- D:论文是个人级 persona,我们是群体级。

### 2.3 每个候选的具体做法与论文依据

**A. Generative Brand Choice(第 11、14–17、29–33 页)**
- 论文流程:先用结构模型估计已有品牌的 δ,再让 LLM 学"文本 → δ"。测试集是**训练期从未出现过的品牌**(Table 1,第 14 页)。
- 我们的对应:
  - "δ"换成行级 logit(r)。每行的标签噪声与 n 有关,小 n 行用收缩估计。
  - 论文提示里给了同市场已知品牌的 δ 作锚点(第 11 页)。我们**主版本不给锚点**,避免与 B 的检索形成混淆。给锚点作消融 `[未运行]`。
  - 论文用 GPT-4 生成品牌与邮编描述(第 9–11 页)。我们**不让 LLM 生成信任度、认知度**(spec §4.2.6)。公司、市场描述只来自测量字段。
- 损失:论文用交叉熵训练文本输出(第 16 页)。我们保持。

**B. Image-Based Similarity(第 8–9、16–19 页)**
- 论文流程:图像 → 嵌入 → 余弦相似度取 20 个最相似 → 欧氏距离重排 → 对 top-k 销量做线性回归得到"朴素预测" → 作为一个特征交给 CatBoost(式 8–10,第 16–17 页)。最佳 k:PTCHM k=17(Table 7,第 19 页)。
- 论文的划分按**时装季**(第 8 页)。我们对应为按上市时间与整体留出。
- **防泄漏**:训练行的相似案例必须排除同一 `entry_id`、同一 `experiment_id` 与近重复(余弦 >0.95 且属性向量相同,spec §5.2)。否则论文的"相似产品销量"特征会把自己的标签带进来。
- CatBoost 改为概率目标加权 Logloss:是否支持直接用 [0,1] 软标签加权 `[未验证,实现前需查文档]`。

**C. Using LLMs for Market Research(第 10–11、16、19–20 页)**
- 论文用 gpt-3.5-turbo-0125 做 conjoint 选择,微调样本是"人类问卷作答转成 assistant 回复"(Figure 1,第 20 页)。
- 我们的对应:每行按固定条数 m 还原样本,标签从 Bernoulli(r) 抽。**风险**:引入抽样噪声,且每行样本数固定后权重与 n 不成比例。
- 温度取值范围 0–2(第 16 页脚注 7);实际使用的温度这里**未核实**。
- 原论文的结论是 LLM 是"人类研究的补充而非替代",**微调带来最可靠的改善,且需要同品类同人群的真人数据**(第 4 页)。我们的数据是否满足 `[未获得]`。

**D. Twin-2K 数字孪生(第 3、7–8 页)**
- 群体 persona = segment 描述 + 上市条件文本。问法固定,模板版本化。
- 校准:用校准分区拟合单调映射。校准**对四个候选一视同仁**(见 §4.4)。

---

## 3. 贯穿四个模型的例子

**来源**:spec §4.3 的假设样例(全部是假设数据,不是真实结果)。
**同一条输入记录(row1)**:E-001 / 公司 F(foreign,category CAT-2,positioning [0,1,1],breadth 12,scale 8.9) / 市场 M2(购买力 0.7,hhi 0.42,竞品价格中位数 18.0,IQR 4.0,渠道 [0.5,0.3,0.2],中文) / 关系(as_of 2026-10-20):awareness 0.15,trust 0.45,coverage 0.35,tenure 0,customer share 0.02 / 策略:定价 20.0(相对竞品 +0.111),本地化 0.6,计划渠道 [0.2,0.3,0.5],频次 4.2,触达 0.31 / **概念 C-001,人群 G1,arm-A,feed,窗口 2026-11-02~11-15,n=25,000,y=94**。
**概念名称**:spec §4.9 把示例概念称为"无香洁面"。我**假设** C-001 就是它,请确认。
**真实结果(此例中为假设数据)**:r = 94 / 25,000 = **0.376%**。
**同一次上市里的另一条**:row3 为 C-002、G1、arm-B,41/25,000 = 0.164%。

| 步骤 | A | B | C | D |
|---|---|---|---|---|
| 1. 输入如何进入 | 全部字段写成一段文字:"公司 F,外资,品类 CAT-2…;市场 M2…;认知度 0.15,信任度 0.45…;定价 20.0,高于竞品中位数 11.1%…;概念文案…;关键帧描述…;人群 G1" | 数值/类别字段直接入表;文案嵌入、关键帧嵌入;在训练分区里找 top-k 相似概念,取其购买率线性组合 | 同 A,外加作答格式:"你是人群 G1 的一员,看到这条广告,14 天内会购买吗?" | 同 C,但没有微调 |
| 2. 模型内部 | 微调后的 LLM 生成 logit 数字 | 相似案例得分 + 全部特征 → CatBoost | 微调后读"买"的概率 | 未微调 LLM 读"买"的概率 |
| 3. 原始输出 | logit = −5.50 | 概率 | P(买) | P(买) = 2.8% |
| 4. 校准与转换 | sigmoid | 无 | 无(或同 D 的统一校准) | 校准集拟合的单调映射 → 0.33% |
| 5. 得到 r̂ | **0.41%**(**示意数字 `[假设]`,模型未运行**) | **0.46%**(`[假设]`) | **0.58%**(`[假设]`) | 校准前 2.80%,校准后 **0.33%**(`[假设]`) |

**对比同一个真实结果(0.376%,y=94,n=25,000),仅示意**

| | 绝对误差(百分点) | 该行 Log loss(per exposure) | 备注 |
|---|---|---|---|
| A 0.41% | 0.034 | 0.024761 | |
| B 0.46% | 0.084 | 0.024828 | |
| C 0.58% | 0.204 | 0.025159 | |
| D 校准前 2.80% | 2.424 | 0.041737 | 体现"LLM 高估购买"的风险 |
| D 校准后 0.33% | 0.046 | 0.024777 | |

- Log loss 用二项式形式 −[y·ln r̂ + (n−y)·ln(1−r̂)] / n。
- Brier(按曝光级):(r̂ − r)² + r(1−r)。**其中 r(1−r)=0.003746 与模型无关**,所以模型排序等价于只比较 (r̂−r)²。按聚合率计算时只看前一项。这是我的推导,不是 spec 原文。
- **单行不能比出谁更好**:一行里 y=94 的抽样误差远大于上面各模型的差距。真正的比较要在全部测试行上做配对自助法(spec §5.3)。

**同一概念排序**
- 真实:row1(C-001)0.376% > row3(C-002)0.164%。差 0.212 个百分点,标准误 0.046,z ≈ 4.57,可排序。
- 若某模型预测 C-001 > C-002,该对记为正确。
- 若模型预测 r̂(C-001) = 0.41%、r̂(C-002) = 0.30%,则正确。

**公司/市场差值例子(spec §4.9,示意)**:同一概念在入口 L 为 0.94%,在入口 F 为 0.38%。这只是 spec 的算术示意,不是实证。真实比较需要同一概念在不同公司/市场下都有真实标签。**这是观测差异,不是因果效应**(spec §7.1)。

---

## 4. 数据与测试设计

### 4.1 共同的最小数据清单

**字段层面沿用 spec §4.2 的 v1 required 字段**。来源列标明谁能提供。

| 类别 | 字段 | 来源 | 状态 |
|---|---|---|---|
| **标签** | `n_exposures`(按曝光送达计数)、`n_conversions`(曝光后 ≤14 天归因购买)、`attribution_window_days`、`randomization_unit`、`experiment_id`、`arm`、`channel`、`window_start/end`、`cluster_size_mean` | **卖家后台或合作方**(广告投放与订单归因日志) | `[未获得]` |
| 分组键 | `concept_id`、`company_id`、`market_id`、`segment_id`、`entry_id` | 我们建 + 合作方 | `[未获得]` |
| 概念(TikTok 素材可得) | 视频文件、时长、画幅、文案/标题、话题标签、语音转文字、屏幕文字 OCR、语言、关键帧、背景音 ID、发布账号与类型、素材中展示的价格 | **TikTok 素材本身** | 取决于素材是否留存 `[未获得]` |
| 概念(需人工) | `concept_attr_vector`(人工确认)、`need_profile`、`segment_onehot` | 受众研究 + 人工 | `[未获得]` |
| 公司 | `category_id`、`positioning_vector`、`portfolio_breadth`、`origin`、`scale_proxy` | 客户 SKU 表、工商/公开数据 | `[未获得]` |
| 市场 | `demand_index`、竞品价格中位数与 IQR、`competition_hhi`、`channel_mix`、`purchasing_power_index`、语言/地区、`ad_cost_index` | 公开统计、平台价格采集 | `[未获得]` |
| **公司在当地的地位** | `local_awareness`、`local_trust`、`channel_coverage`、`tenure_months`、`existing_customer_share`;`as_of` 与 `measurement_source` | **上市前品牌追踪问卷**(信任度、认知度);覆盖率、客户占比来自客户内部/CRM | `[未获得]`;代理指标(搜索指数)须标"代理" |
| 策略 | 上市价、相对竞品价、本地化评分(两名人工评分员)、计划渠道、`plan_freq`、`plan_reach` | 价格表、媒介计划 | `[未获得]` |

**不能来自 TikTok 公开页面的**:播放、点赞、评论、收藏等都是上市后结果,按 spec §4.2.6 属于泄漏,**不得作输入**。LLM 生成的信任度/认知度/购买力也不得作观测值。

### 4.2 标签匹配检查(上线前必做)
对每一条记录检查:
1. 曝光日志与订单日志能用同一键(概念、公司、市场、人群、arm、渠道、窗口)连接。
2. n ≥ y,且 y ≤ 同一时段整体归因订单数。
3. 窗口已完整:`window_end` + 14 天 ≤ 数据导出日。
4. 分母按"曝光送达"计数,不是页面访问或播放数。
5. 人群定义在曝光侧与购买侧一致。**平台能否按人群拆分归因购买是最大未知 `[未验证]`**。
6. 退货、取消、重复订单的处理规则已写明。
7. 记录匹配率、未匹配行数、丢弃原因逐项报告。通过线是占位值,需业务确认。

**以下都不能当真实标签**:
- 公开播放量:不是按人群的曝光送达,也不是购买。
- 页面显示的 sold 数:没有曝光分母,没有 14 天归因窗口,也没有人群。
- 模拟数据:没有真实结果可对。只能用于代码测试。

### 4.3 数据划分(四个候选完全相同)
- 同一次上市(`entry_id`)及同一实验的所有 arm 放在同一分区(spec §5.2)。
- 近重复文案或素材(余弦 >0.95 且属性向量相同)放同一组。
- 训练 / 校准 / 测试三分区,**测试集只用一次**,校准集与测试集物理分开(spec §5.2)。
- 微调、检索、嵌入拟合、标准化器、词表,全部只在训练分区拟合。
- 微调与相似案例检索只能用**当时已可得**的历史:行可得时间 = `window_end` + 14 天。
  - 时间留出:对每个测试行,检索池和训练集只含可得时间 ≤ 该行上市日的行。
  - 实体留出(公司、市场、概念、入口):四个模型使用**同一训练分区**,并排除被留出实体。这类留出不做时间过滤,A/C 需要在每个折叠上训练一次,不可能按行重训。
- 每个候选的调参预算一致:≤12 组配置,在同一验证分区上选(参照 spec §4.7 的配置数),随机种子数相同。

### 4.4 指标定义(按 spec §5.3 / §6 核对)

| 指标 | spec 的规定 | 本方案的具体化 |
|---|---|---|
| Log loss | "按概念汇总,按曝光加权,所有模型权重相同" | 行级二项 Log loss 按 n 加权;**主口径为全部曝光加权**,另报概念等权。r̂ 截断在 [1e-6, 1−1e-6]。`[拟定]` |
| Brier | 同上 | 同上;聚合率口径下比较 (r̂−r)²,并注明模型无关常数项 r(1−r) |
| 配对排序准确率 | 概念排序用 pairwise accuracy / Kendall τ;**真实率含抽样误差,必须传播;无法排序的对单独报告** | **spec 没有写具体公式与权重。** `[拟定]`:配对限定在同一 `entry_id × segment × channel × window` 内的不同概念;真实差经双比例检验 |z|<1.96 记为"不可排序",单独报告;其余对按 min(n_i,n_j) 加权。同时报等权版本 |
| 平均购买率绝对误差(新增) | spec 无 | `[拟定]` 主口径 = 按曝光加权的 mean |r̂ − r|×100(百分点);副口径 = 各留出组的聚合偏差 |Σn·r̂/Σn − Σy/Σn|×100 |
| 校准 | ECE + 校准曲线,按市场/公司/关系分位分层 | 同 spec |
| 差值 | |τ̂ − τ̂_RCT|,**仅限随机实验子集** | 同 spec |
| 阈值 | **§6 全部是占位值,需业务确认** | 本文不设通过线 |

**统一校准**:对四个候选都在同一校准分区上做同样的温度/偏置校准(spec §4.7 S2 的"校准 bias/temperature"),**同时报校准前与校准后**。否则 D 的校准会让它占便宜,而其他模型没有。

### 4.5 留出测试(沿用 spec §5.1,分开报告)
| 留出类型 | 支持的结论 | 前提 |
|---|---|---|
| 概念(核心) | 同公司同市场的新概念与排序 | — |
| 公司(整个公司所有市场) | 公司特征迁移 | spec 要求 ≥3–4 家可比公司 `[未获得]` |
| 入口(整个公司×市场×时期) | **新公司×新市场组合,本问题的核心测试** | 需要多个入口 |
| 市场(所有公司) | 新市场迁移 | 需要多个市场 |
| 时间 | 时间稳定性 | 需要多个时期 |

不要合并成一个"泛化分数"(spec §6)。若某类留出样本不足,报告"不可判定"(spec §3)。

**同一概念跨条件的差值测试**
- 取同一概念在两个**可比**入口(同品类、价格带在竞品中位数 ±X% 内、同 14 天窗口,X 为占位值)下的真实率。
- 比较模型预测差与观测差:符号一致率、|Δ̂−Δ_obs|,并传播两端抽样噪声。
- **这是观测差异,不是因果**(spec §7.1)。只有在随机实验内的 arm 差才能谈 ITT。

### 4.6 参照基线(非候选,用于判断四个候选是否有用)
- R0:训练分区的分层历史均值(按人群、渠道)。
- R1:只用结构化字段的 logistic 回归。
- R2:Demand Estimation 的表示方式——预训练嵌入 + PCA(论文 P=6,第 11 页)+ logistic。**这是它唯一可保留的部分。**
- R3:spec v1.4 的冻结编码器 + MLP(内部参照)。

---

## 5. 各候选的数据依赖与风险汇总

| | 必须有 | 缺了会怎样 |
|---|---|---|
| A | 足够多的行、LoRA 微调资源、目标市场语言支持 | 行数少则过拟合;未核实的底座质量 |
| B | 概念素材与历史标签、足够多相似案例 | 检索池稀疏则退化为 CatBoost + 嵌入 |
| C | 微调权限、数据合规许可、足够样本 | 无法微调则退化为 D |
| D | 群体描述、校准集 | 校准集太小则映射不稳 |
| 全体 | 真实 n、y;`as_of` ≤ 上市日的关系测量 | **没有真实标签,四个模型都无法评估** |

---

## 6. 现在还缺什么、没做什么

| 项 | 状态 |
|---|---|
| 真实曝光数 n 与 14 天归因购买数 y(同一行粒度) | `[未获得]` |
| 按人群拆分的归因 | `[未验证]` 平台能否提供 |
| 上市前认知度与信任度的问卷测量 | `[未获得]` |
| 行数、公司数、市场数、入口数 | `[未获得]`,决定哪些留出可做 |
| 任何模型的训练或评测 | `[未运行]` |
| 底座型号锁定、价格、API 可用性 | `[未核实]` |
| spec 增补:`concept_image` 升级为可选字段 | 已确认(用户同意) |
| 排序指标公式与权重(§4.4 拟定版) | 已确认(用户同意) |
| 读的 spec 是否为 "(2)" 版 | 已确认,同一版 |
| 真实标签的获取方式 | 只能由卖家后台/合作方导出;公开页面爬取不能得到 n 与 y |

---

## 7. 给 CEO 的英文总结

> We are comparing four prediction approaches, each taken from a published research method, on one shared task: at launch, given the product, the marketing concept, price, channel, audience, the company, the market, and the company's standing in that market, predict the share of exposures that lead to a purchase within 14 days.
>
> The four are: (A) a fine-tuned large language model that reads the launch description and outputs a purchase rate, from *Generative Brand Choice*; (B) a retrieval approach that finds similar past creatives by image similarity and feeds their results into a gradient-boosted model, from *Image-Based Similarity for Demand Forecasting*; (C) a fine-tuned GPT that imitates survey respondents, from *Using LLMs for Market Research*; and (D) an LLM that role-plays the target consumer group, with its output calibrated against real results, from *Twin-2K-500*. We dropped *Demand Estimation with Text and Image Data* as a candidate because it needs competitor choice sets that we do not have; we keep only its embedding idea as a baseline.
>
> Fairness comes from four rules. All four models see the same fields and the same launch-time TikTok creative. All four predict the same test records, with every record from one launch kept in the same split. All four are scored with the same metrics — log loss, Brier score, pairwise ranking accuracy and mean absolute error in percentage points — plus the same calibration step. And we test on whole companies, markets and launches held out, not just random rows.
>
> What is missing is the data. We do not yet have real exposure counts and 14-day attributed purchase counts at the record level. Public view counts, page "sold" numbers and simulated data cannot replace them. We also lack pre-launch awareness and trust survey data. None of the four models has been run yet, so everything here is a design, not a result. Once we receive a real sample, we can tell within days which holdout tests we can run and which comparisons we can honestly claim.

---

## 8. 论文索引(核对用)

| 简称 | 文件 | 主要引用页(PDF) |
|---|---|---|
| GBC | Generative Brand Choice | 8(Numerator 数据)、9–11(GPT-4 描述与提示)、14(Table 1 划分)、16–17(模型与 Table 2)、29–30(Mistral-7B-Instruct-v0.1,Table 4/5)、33(LoRA)、50(text-embedding-3-small) |
| IMG | Image-Based Similarity | 8(划分与指标)、9(CatBoost)、14(ViLT)、16–17(ACHM,式 8–10)、18–19(FashionCLIP,Table 7) |
| DEM | Demand Estimation with Text and Image Data | 2–3(方法与 Amazon 40 品类)、5–6(VGG19/ResNet50/InceptionV3/Xception;USE;Sentence Transformer)、9–12(选择实验、Table 1) |
| LLM | Using LLMs for Market Research | 4(结论)、10–11(gpt-3.5-turbo-0125、价格)、15–16(conjoint、温度)、19–20(微调) |
| TWIN | Twin-2K-500 | 3(定价研究)、6(重测准确率)、7–8(Table 2 与失真) |
| VU | Visual Uniqueness | 14(ResNet ImageNet 512 维对照);不作候选 |
