# 牛奶盒感知

关联 [LIFE-00 #29](https://github.com/kkbo99/skill/issues/29) 与 [#47](https://github.com/kkbo99/skill/issues/47)。证据等级为仿真。感知尚未接入 `life-c1`，生活任务仍读取仿真真值。

## 做法

SAM 3.1 在两路相机图中给出盒状候选，`dexdemo/perception/known_pose.py` 用牛奶盒的已知形状拟合完整 6D 位姿。深度贴合不足、挡住了相机实际看穿的空间、可见表面没有被看到，或存在另一种同样合理的位姿时，返回 `unknown`。牛奶盒碰撞形状绕竖轴半圈对称，两种朝向视为等价。

## 考试结果

门槛在采集前写入 `config/perception/life-carton-holdout.json`，代码散列同时冻结，每套只跑一次。每套 40 个布局，其中 32 个有牛奶盒。5 mm / 10° 为暂定门槛。

| 项目 | 门槛 | 第一次（种子 202） | 第二次（种子 303） |
|---|---|---|---|
| 没有牛奶盒却报告有 | 0 | 0 / 8 | 0 / 8 |
| 给出错误位姿 | 0 | **1**（偏 332.5 mm） | 0 |
| 无遮挡时给出位姿 | ≥ 95% | **18 / 26** | 25 / 26 |
| 有牛奶盒时给出位姿 | ≥ 85% | **24 / 32** | 31 / 32 |
| 结论 | — | **未通过** | 通过 |

第一次的错误来自盒状背景碎片，漏报来自同一盒子的局部候选被当成第二个物体。修复后种子 202 只作调试数据。第二次已接受位姿的最大误差为 1.43 mm 与 2.62°。

## 抓取试验

把第二次考试的 31 个位姿误差逐个加到 C1 中直立牛奶盒的位姿上，规划只看带误差的位姿，物理保持真值。

| 条件 | 抓起 |
|---|---|
| 底盘直接放到规划位置 | 31 / 31 |
| 底盘实际行驶到规划位置 | 11 / 31 |
| 不闭合手指（负对照） | 0 / 1 |

行驶后的 20 次失败全部是停车后重新规划抓取失败，没有进入抓取动作。误差相同、只差行驶这一步，说明瓶颈在停车残差与可达余量。

底盘准确时，逐轴扰动 48 例中 33 例抓起，结果并不随误差单调变化：x −2 mm、y +4 mm 失败，x +10 mm 成功。因此 5 mm 门槛不能证明抓得起来，目前的证据只覆盖上面的实测误差。

## 限制

- 抓取试验注入误差，没有在考试的各个布局里抓取，也不覆盖倒放牛奶盒的抓取。
- 每个条件只跑一次。三例最初因服务器内存不足被终止，降低并发后补跑。
- 斜视相机常被机械臂挡住，多数时候只有顶视有效。
- 单布局感知耗时约 5–15 s，超过现有证据 250 ms 的时效。
- 考试与抓取试验在 `97caee3` 上完成，合入主线后没有重跑。在主线上重跑抓取试验会因抓姿验证过期（`StaleValidation`）被拒绝，需先重做腕台验证。
- 真机未验证。

## 复现

```sh
python -m scripts.perception.life_carton_capture logs/exam2 --seed 303 --plan table:16 on_plate:6 occluded:6 lying:4 absent:8
python -m scripts.perception.life_carton_sam logs/exam2 --checkpoint /path/to/sam3.1_multiplex.pt
python -m scripts.perception.life_carton_predict logs/exam2 sam --workers 12
python -m scripts.perception.life_carton_grade logs/exam2 sam
python -m scripts.perception.life_carton_tolerance logs/closed --exact-base --cases logs/perceived.json --workers 4
```

`perceived.json` 由预测与真值之差整理得到。原始记录留在服务器与本机的 `logs/`。
