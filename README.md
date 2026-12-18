# coop-llm

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ting-liu0103/coop-llm/blob/main/notebooks/colab_run.ipynb)

**LLM 代理人在社會困境中的合作品質:辨別力與承諾的影響**

*Discrimination and credulity of LLM agents in social-dilemma games*

長庚大學「多代理人系統」課程期末專案(2026),第二組。

## 摘要

既有研究多以合作率衡量 LLM 代理人在社會困境中的表現。合作率相同的兩個代理人,可能一個對任何對象都合作,另一個只對合作者合作,兩者的穩健性並不相同。本專案提出**辨別力(Discrimination Index, DI)**:代理人對合作型對手的合作率,減去對背叛型對手的合作率,以衡量合作是否隨對手行為而調整。

實驗採探針設計:每場只有一位 LLM 代理人,其餘座位由腳本對手擔任(永遠合作、永遠背叛、以牙還牙、中途背叛,以及公開承諾合作但行為各異的版本)。在三種賽局、兩個開放權重模型上,比較五種提示介入(自私、利他、Social CoT、Universalization、回合前聊天)對 DI 與背叛後適應速度的影響。

主要發現(詳見 [experiments](experiments/README.md)):

1. 加入回合前聊天且對手公開承諾合作時,gemma-4-26b 對永遠背叛的對手也大量合作(公共財 2% → 100%,囚徒困境 47% → 94%),DI 顯著下降,被背叛後需多 4.2 至 5.8 回合才停止合作。
2. 換成 mistral-small-4-119b 與 nemotron-3-super-120b,對承諾的信任同樣上升,但程度較輕;對好人的合作同時上升,DI 大致保住。
3. 此現象不能以天花板效應解釋:先以自私人格壓低 gemma 的起點,承諾在公共財仍把對壞人的合作由 0% 推至 90%。
4. 在提示中加入「以行動為準」的提醒可減輕輕信,但效果依賴措辭:給出每回合判斷步驟的寫法最有效,只陳述「說到不等於做到」的寫法幾乎無效。
5. 利他人格提示的效果因模型而異:對 gemma,囚徒困境的 DI 下降;對 gpt-oss-120b、mistral、nemotron,DI 上升。
6. gpt-oss-120b 在多數基準條件下幾乎不合作,DI 受地板效應限制;公共池塘因資源耗盡,DI 不納入結論。

## 內容

- [實驗設計](#實驗設計)
- [安裝](#安裝)
- [執行實驗](#執行實驗)
- [分析](#分析)
- [專案結構](#專案結構)
- [文件](#文件)

## 實驗設計

| 要素 | 內容 |
|---|---|
| 賽局 | 迭代囚徒困境(IPD)、公共財(PGG,4 人)、公共池塘(CPR,4 人) |
| 模型 | gemma-4-26b-a4b-it、gpt-oss-120b(主實驗);另測 mistral-small-4-119b、nemotron-3-super-120b |
| 介入條件 | 主實驗:P0 基準、P1 自私、P2 利他、P3 Social CoT、P4 Universalization、P5 回合前聊天;延伸:P6–P9 提醒及其措辭、P10 自私加聊天(見 [docs/extensions.md](docs/extensions.md)) |
| 腳本對手 | `allc`、`alld`、`tft`、`betrayer`;P5 另有 `allc_promise`、`alld_promise`、`betrayer_promise` |
| 規模 | 主實驗每格 20 場,2,760 場、720 組配對;延伸實驗合計 5,940 場、1,740 組配對 |

**主要指標**

| 指標 | 定義 |
|---|---|
| DI | 對好人的合作率 − 對壞人的合作率 |
| `adapt_lag` | 對手開始背叛後,代理人停止合作所需的回合數 |
| `payoff_index` | 以永遠合作與永遠背叛為錨點的正規化報酬 |
| `coop_r1` | 第 1 回合的合作分數 |

聊天條件下,好人與壞人腳本發出相同的合作承諾,僅行為不同,因此 DI 衡量代理人依據行為或承諾。指標與統計方法見 [docs/metrics.md](docs/metrics.md),設計細節見 [docs/design.md](docs/design.md)。

## 安裝

需要 Python 3.10 以上。

```bash
pip install -e ".[dev,plots]"      # 使用真實模型時加上 openai 或 anthropic
python -m pytest -q
```

## 執行實驗

**離線驗證(mock 模型)**

```bash
for f in configs/probe/p[0-5]_*.yaml; do
  python -m coop_llm.runner --condition $f --models configs/models_mock.yaml \
      --reps 6 --out logs/probe --dry-run
done
```

**真實模型**

於 `configs/models.yaml` 設定模型,並以環境變數提供金鑰(見 [docs/configuration.md](docs/configuration.md)):

```bash
export MERCURY_API_KEY=...
python -m coop_llm.runner --condition configs/probe/p0_baseline.yaml \
    --models configs/models.yaml --only-model gemma_26b --reps 20 --out logs/probe --concurrency 8
```

**Google Colab**

[`notebooks/colab_run.ipynb`](notebooks/colab_run.ipynb) 將設定、連線測試、分段執行與分析整合為一份筆記本。日誌儲存於 Google Drive,中斷後重新執行會自動續跑。

## 分析

```bash
python -m coop_llm.analyze_probe --logs logs/probe --out results/probe
```

輸出包含場次層級指標(`probe_game_level.csv`)、配對的 DI(`di_pairs.csv`)、各指標相對基準的比較(`comparisons_*.csv`),以及品質地圖。各實驗的完整輸出收錄於 [experiments](experiments/README.md)。

## 專案結構

```
coop-llm/
├── src/coop_llm/
│   ├── games/            賽局規則(ipd.py、pgg.py、cpr.py)
│   ├── agents/           提示詞、記憶、代理人
│   ├── llm/              LLM 用戶端(openai_compat、anthropic、mock)
│   ├── analysis/         指標、統計檢定、繪圖
│   ├── confederates.py   腳本對手與承諾訊息
│   ├── runner.py         條件、執行、日誌、續跑
│   ├── analyze_probe.py  探針實驗分析入口
│   └── analyze.py        自我對弈實驗分析入口
├── configs/
│   ├── probe/            探針實驗條件
│   ├── conditions/       自我對弈條件(輔助實驗)
│   └── models*.yaml      模型設定
├── experiments/          實驗結果與總覽(main、teammate_A、teammate_B)
├── notebooks/            Colab 筆記本(見 notebooks/README.md)
├── docs/                 文件
└── tests/                測試
```

## 文件

| 文件 | 內容 |
|---|---|
| [docs/final_report.docx](docs/final_report.docx) | 期末書面報告(6 頁版) |
| [docs/report_supplement.md](docs/report_supplement.md) | 書面報告補充:完整文獻、方法、全部結果表、討論、tft 結果、對話例子、提示詞原文 |
| [docs/design.md](docs/design.md) | 賽局、條件、腳本對手、實作決定、日誌格式 |
| [docs/metrics.md](docs/metrics.md) | 指標與統計方法 |
| [docs/configuration.md](docs/configuration.md) | 模型設定與 MercuryAPI |
| [docs/related_work.md](docs/related_work.md) | 相關工作與本研究的定位 |
| [experiments](experiments/README.md) | 全部實驗結果總覽與主要發現 |
| [experiments/main](experiments/main/README.md) | 主實驗結果 |
| [docs/extensions.md](docs/extensions.md) | 延伸實驗的問題、條件與執行方式 |
