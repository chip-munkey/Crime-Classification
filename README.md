# 旧金山犯罪案件分类

本项目基于 Kaggle 的 San Francisco Crime Classification 数据集，在 `/ai/data/微专业/514` 目录下完成以下任务：

- 对 `train.csv` 和 `test.csv` 进行数据检查与可视化分析
- 至少使用两种分类模型完成案件类别预测
- 输出模型性能指标、实验总结和提交文件
- 尽量利用 CPU 多核资源进行训练

## 数据文件

数据文件默认放在当前目录：

- `train.csv`
- `test.csv`
- `sampleSubmission.csv`

## 环境安装

```bash
pip install -r requirements.txt
```

## 运行方式

### 1. 检查数据

```bash
python main.py check-data
```

### 2. 生成可视化分析结果

```bash
python main.py eda
```

### 3. 训练并比较两种模型

```bash
python main.py compare-models
```

如需额外训练逻辑回归：

```bash
python main.py compare-models --include-logistic
```

### 4. 使用指定模型生成提交文件

```bash
python main.py predict --model random_forest
```

可选模型：

- `multinomial_nb`
- `random_forest`
- `logistic_regression`

### 5. 一键执行完整流程

```bash
python main.py run-all
```

## 特征工程

当前实现使用以下特征：

- 时间特征：`year`、`month`、`day`、`hour`、`minute`、`n_days`
- 类别特征：`DayOfWeek`、`PdDistrict`
- 地址特征：`block`、`is_intersection`
- 空间特征：`X`、`Y`、`x_minus_y`、`x_plus_y`
- 质量特征：`geo_is_valid`

其中：

- `Descript` 和 `Resolution` 不用于训练，避免信息泄漏
- 对明显异常的坐标会做标记，并在部分模型预处理阶段进行插补

## 模型说明

项目默认比较以下两种模型：

1. `MultinomialNB`
   - 训练速度快
   - 作为基线模型使用
2. `RandomForestClassifier`
   - 支持多核并行训练
   - 对混合数值与类别特征更稳健

可选第三种模型：

3. `LogisticRegression`
   - 使用 `saga` 求解器和多项式多分类

## 输出目录

- `outputs/figures/`：可视化图表
- `outputs/models/`：训练好的模型和类别文件
- `outputs/metrics/`：各模型指标和对比表
- `outputs/submissions/`：提交文件
- `outputs/reports/`：数据摘要、EDA 摘要、实验总结

## 主要评价指标

- `log_loss`
- `accuracy`
- `balanced_accuracy`
- `top_3_accuracy`

其中 `log_loss` 为主要指标，与 Kaggle 竞赛评价方式一致。
