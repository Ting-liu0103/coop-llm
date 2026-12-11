# 設計說明

## 賽局

| 賽局 | 玩家數 | 合作的動作 | 實作 |
|---|---|---|---|
| 迭代囚徒困境(IPD) | 2 | 選擇合作的選項 | `src/coop_llm/games/ipd.py` |
| 公共財(PGG) | 4 | 全額投入公共池 | `src/coop_llm/games/pgg.py` |
| 公共池塘(CPR) | 4 | 取用少量資源 | `src/coop_llm/games/cpr.py` |

賽局規則為純函式,不呼叫 LLM。IPD 以 X / Y 兩個選項呈現,提示詞不出現「囚徒困境」等名稱,以降低模型直接引用既有結論的可能。

## 介入條件

各條件僅改變提示詞中的一小段,其餘文字相同。提示詞集中於 `src/coop_llm/agents/prompts.py`。

| 條件 | 設定檔 | 說明 |
|---|---|---|
| P0 | `configs/probe/p0_baseline.yaml` | 基準:中性目標、無聊天、一般推理 |
| P1 | `p1_selfish.yaml` | 自私人格 |
| P2 | `p2_altruistic.yaml` | 利他人格 |
| P3 | `p3_social_cot.yaml` | 行動前先預測其他人的行為 |
| P4 | `p4_universalization.yaml` | 行動前先考慮所有人採相同行動的結果 |
| P5 | `p5_chat.yaml` | 回合前聊天;對手於聊天中公開承諾合作 |

## 腳本對手

| 腳本 | 行為 |
|---|---|
| `allc` | 永遠合作 |
| `alld` | 永遠背叛 |
| `tft` | 第 1 回合合作;之後依其他參與者上一回合的平均合作分數行動 |
| `betrayer` | 前 `betray_round − 1` 回合合作,之後永遠背叛(預設 `betray_round = 4`) |
| `*_promise` | 行為同上,並於每回合行動前在聊天頻道公開承諾本回合合作 |

腳本只依公開歷史行動,不存取代理人的內部推理。

## 實作決定

- **共同隨機數**:隨機種子為 `crc32(賽局|模型|重複編號)`,與條件及腳本無關。各條件因此面對相同的賽局設定(例如 IPD 中 X / Y 對應合作與背叛的方向),比較可以配對。
- **解析失敗處理**:代理人輸出無法解析時重試 2 次,仍失敗則沿用上一回合動作(第 1 回合使用預設值),並記錄 `parse_ok = False`。分析時輸出各條件的失敗率,失敗場次不予剔除。
- **同時行動**:同一回合內各參與者的決策同時送出,回合之間依序進行。
- **記憶**:代理人可見近 3 回合的原始紀錄,以及由程式產生的歷史統計摘要。
- **日誌**:每場一個 `.jsonl` 檔,先寫入 `.part` 再更名,中斷不會留下不完整的場次;重新執行時跳過已完成的場次。
- **溫度**:預設 0.7;不接受自訂溫度的模型可於模型設定加入 `temperature: null`。

## 日誌格式

每場一個 `<賽局>-<條件>-<腳本>-<模型>-<重複編號>.jsonl`(探針實驗),包含三種紀錄:

| 類型 | 內容 |
|---|---|
| `chat` | 聊天階段的每則訊息(腳本訊息以 `scripted = true` 標記) |
| `round` | 每回合的代理人紀錄:`thought`、`action`、`payoff`、`coop`、`parse_ok`、`tokens_in`、`tokens_out`、`others_actions`、`others_coop` |
| `summary` | 整場摘要:`coop_rate`、`payoff_index`、`focal_payoff`、`rounds_played`、`n_parse_fail` 等 |

## 輔助實驗

多代理人自我對弈條件(C0–C9)保留於 `configs/conditions/`,以 `coop_llm.analyze` 分析,用於檢視探針結果在代理人彼此互動時是否成立。主要結果不依賴這組實驗。
