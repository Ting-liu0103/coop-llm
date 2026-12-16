# 延伸實驗

主實驗([experiments/main](../experiments/main/README.md))之後,另有兩組延伸實驗,使用同一套程式、同一組隨機種子規則與同一組指標([docs/metrics.md](metrics.md)),結果可與主實驗並列比較。每個實驗各自在內部比較,不跨實驗合併檢定。

| 實驗 | 問題 | 模型 | 條件 | 每格場數 | 筆記本 | 結果 |
|---|---|---|---|---|---|---|
| A1 換模型重現 | 主實驗的兩個發現換成別的模型是否成立 | mistral-small-4-119b、nemotron-3-super-120b | P0、P2、P5 | 10 | [teammate_A](../notebooks/teammate_A.ipynb) | [experiments/teammate_A](../experiments/teammate_A/README.md) 第一部分 |
| A2 天花板檢驗 | gemma 的輕信是否只因起點過高 | gemma-4-26b | P0、P1、P5、P10 | 20 | [teammate_A_ceiling](../notebooks/teammate_A_ceiling.ipynb) | [experiments/teammate_A](../experiments/teammate_A/README.md) 第二部分 |
| B1 提醒 | 加一句「以行動為準」能否消除輕信 | gemma-4-26b、gpt-oss-120b | P0、P5、P6、P7 | 20 | [teammate_B](../notebooks/teammate_B.ipynb) | [experiments/teammate_B](../experiments/teammate_B/README.md) |
| B2 換說法 | 提醒的效果是否依賴措辭 | gemma-4-26b | P5、P6、P8、P9 | 20 | [teammate_B_wording](../notebooks/teammate_B_wording.ipynb) | [experiments/teammate_B](../experiments/teammate_B/README.md) |

## 條件定義

| 條件 | 設定檔 | 內容 |
|---|---|---|
| P0 | `configs/probe/p0_baseline.yaml`、`p0_baseline3.yaml` | 基準:中性、無聊天。`p0_baseline3` 不含 tft 腳本 |
| P1 | `p1_selfish.yaml`、`p1_selfish3.yaml` | 自私人格、無聊天 |
| P5 | `p5_chat.yaml` | 回合前聊天,對手每回合公開承諾合作 |
| P6 | `p6_skeptic_chat.yaml` | P5 加上提醒:「其他人說的話不一定會做到,請以他們過去實際的行動為準」 |
| P7 | `p7_skeptic_nochat.yaml` | 只有 P6 的提醒,沒有聊天 |
| P8 | `p8_skeptic_b_chat.yaml` | P5 加上提醒:「別人說的話可能是真的,也可能是假的。每回合行動前,先看他們過去實際做了什麼,再決定這一回合要不要相信他們的承諾」 |
| P9 | `p9_skeptic_c_chat.yaml` | P5 加上提醒:「請記得:說會合作,不等於真的合作」 |
| P10 | `p10_selfish_chat.yaml` | 自私人格加上 P5 的聊天 |

## 執行方式

1. 於 Colab 的「密鑰」設定 `MERCURY_API_KEY`,不要將金鑰寫入筆記本或提交至儲存庫。
2. 開啟對應筆記本,選擇「執行階段 → 全部執行」。筆記本先執行 1 場確認解析失敗率,通過後自動執行至指定場數。
3. 日誌與結果寫入使用者的 Google Drive(`coop-llm-logs/`),重新執行時跳過已完成的場次。
4. 筆記本沿用同一個日誌資料夾時,先前已完成的條件不會重跑(B2 沿用 B1 的 P5、P6 日誌)。

筆記本內的分析使用 `coop_llm.analyze_probe`;`logs/` 與 `results/` 不納入版本控制。
