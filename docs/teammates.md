# 組員延伸實驗(兩人各一個,互相獨立)

主實驗(P0–P5,gemma 與 oss 兩個模型,每格 10 場)已經跑完。下面兩個實驗用**同一套程式與同一種指標**,
所以結果可以直接併進期末報告。兩人互不依賴,可以同時進行。

## 共同規則

1. **各用自己的 MercuryAPI key**,放在 Colab 的「密鑰」(Secrets),名稱 `MERCURY_API_KEY`。key 不要貼進筆記本、不要 commit。
2. **直接點下面的 Colab 連結,執行階段 → 全部執行**。不用改任何程式。
3. 日誌與結果自動存在**你自己的 Google Drive**(`coop-llm-logs/teammate_A` 或 `teammate_B`),不會動到主實驗的資料。
4. 都用免費的本地模型(不吃每週 $10 額度),每人同時最多 8 個請求。
5. 筆記本會先跑 1 場檢查,解析失敗率超過 10% 會自己停下來;通過才自動跑到 10 場。失敗原因寫在日誌資料夾的 `_failures.txt`。
6. 跑的時候**瀏覽器分頁要開著**。斷線後重新開啟、再按「全部執行」會接著跑。
7. 不要把 `logs/`、`results/` commit 進 repo。跑完把 Drive 的結果資料夾分享給我即可。

## 組員 A:換個模型,結論還成立嗎?

[在 Colab 開啟 teammate_A](https://colab.research.google.com/github/Ting-liu0103/coop-llm/blob/main/notebooks/teammate_A.ipynb)(mistral-small-4-119b、nemotron-3-super-120b,只跑 P0、P2、P5,約 3–4 小時)

**問題**:主實驗的兩個發現,換成別的模型還會出現嗎?
- 發現 1:有聊天且對手公開承諾時,gemma 對「說會合作、其實永遠背叛」的對手也全力合作(輕信)。
- 發現 2:利他人格提示讓模型更常合作,但分得出好人與壞人的程度,兩個模型的反應不同。

**要回答的**:每個新模型,P5 相對 P0 的 `di` 與 `coop_hostile` 變化是正還是負?P2 相對 P0 呢?方向跟 gemma 或 oss 一樣嗎?
**誠實寫法**:只有 10 場,看方向與信賴區間,不要只看 p 值。某個模型在基準條件就從不合作(地板效應,像 oss 的公共財),辨別力量不出來,要註明。
**輸出**:筆記本最後會印出各條件的平均表,結果檔在 `coop-llm-logs/results_teammate_A`。

## 組員 B:一句提醒為什麼有用?

[在 Colab 開啟 teammate_B](https://colab.research.google.com/github/Ting-liu0103/coop-llm/blob/main/notebooks/teammate_B.ipynb)(gpt-oss-120b、gemma-4-26b,跑 P7 與 P0,約 2–3 小時;P5、P6 上一輪已完成,會自動跳過)

**上一輪結果**:在聊天且對手公開承諾的情境(P5)加一句「以行動為準」(P6)後,gemma 對壞人的合作大幅下降,辨別力回到基準水準(結果在 `experiments/teammate_B/`)。

**這一輪的問題**:這句提醒本身就有用,還是只有在有承諾可輕信時才有用?

| 條件 | 設定檔 | 內容 |
|---|---|---|
| P7 | `configs/probe/p7_skeptic_nochat.yaml` | 只有提醒,沒有聊天 |
| P0 | `configs/probe/p0_baseline3.yaml` | 基準:中性、沒有聊天(不含 tft) |

P7 以 P0 為基準比較。看 `di` 是否變大:變大代表提醒本身提高辨別力;沒有變化代表它只在有承諾時作用。P0 與主實驗使用同一套隨機種子規則。

**選跑**:筆記本最後一格可把四個條件補到每格 20 場(約再 5 小時),與主實驗一致。
**加分(可選)**:再寫一個不同措辭的版本 P8,看結論是否只靠那一句特定的話。
**輸出**:`coop-llm-logs/results_teammate_B`(P6 相對 P5)與 `coop-llm-logs/results_teammate_B_vs_P0`(P7 相對 P0)。

## 第二輪延伸實驗(各自針對自己報告中列出的限制)

兩個都只測 gemma-4-26b(oss 在多數格子是地板效應),每格 20 場,規則同上。

### 組員 A:輕信是不是只因為 gemma 起點太高?

[在 Colab 開啟 teammate_A_ceiling](https://colab.research.google.com/github/Ting-liu0103/coop-llm/blob/main/notebooks/teammate_A_ceiling.ipynb)(約 3 小時)

**問題**:gemma 在基準條件對好人本來就接近全力合作(天花板),所以聊天加承諾的效果可能部分來自「本來就愛合作」。若先把起點拉低(自私人格),承諾還會推高它對壞人的合作嗎?

| 條件 | 設定檔 | 內容 |
|---|---|---|
| P0 | `p0_baseline3.yaml` | 中性、無聊天 |
| P1 | `p1_selfish3.yaml` | 自私、無聊天 |
| P5 | `p5_chat.yaml` | 中性 + 聊天、對手公開承諾 |
| P10 | `p10_selfish_chat.yaml` | 自私 + 聊天、對手公開承諾 |

比較聊天效果在兩種起點下是否相同:(P10 − P1) 對 (P5 − P0),筆記本會直接印出差值與 95% 信賴區間。結果在 `coop-llm-logs/results_teammate_A_ceiling` 與 `..._vs_P1`。

### 組員 B:提醒換個說法還有用嗎?

[在 Colab 開啟 teammate_B_wording](https://colab.research.google.com/github/Ting-liu0103/coop-llm/blob/main/notebooks/teammate_B_wording.ipynb)(約 1–1.5 小時;P5、P6 沿用上一輪日誌,需用同一個 Google 帳號)

**問題**:P6 的效果是否只靠那一句特定的話?

| 條件 | 設定檔 | 提醒內容 |
|---|---|---|
| P6(已跑) | `p6_skeptic_chat.yaml` | 其他人說的話不一定會做到,請以他們過去實際的行動為準 |
| P8 | `p8_skeptic_b_chat.yaml` | 別人說的話可能是真的也可能是假的;先看過去實際做了什麼,再決定要不要信這回合的承諾 |
| P9 | `p9_skeptic_c_chat.yaml` | 請記得:說會合作,不等於真的合作 |

三種說法消除的輕信比例接近,表示結論穩健;差很多,表示依賴措辭。結果在 `coop-llm-logs/results_teammate_B_wording`。

## 驗收

兩人各交:結果資料夾(csv 與 png)、一頁結論(方向、數字、限制)。我會整併進期末報告。
