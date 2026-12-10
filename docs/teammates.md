# 組員延伸實驗(兩人各一個,互相獨立)

主實驗(P0–P5,gemma 與 oss 兩個模型,每格 10 場)已經跑完。下面兩個實驗用**同一套程式與同一種指標**,
所以結果可以直接併進期末報告。兩人互不依賴,可以同時進行。

## 共同規則

1. **各用自己的 MercuryAPI key**,放在 Colab 的「密鑰」(Secrets),名稱 `MERCURY_API_KEY`。key 不要貼進筆記本、不要 commit。
2. 開 `notebooks/colab_run.ipynb`(Colab 徽章在 README),照第 1–4 格跑到「smoke test 通過」。
3. 輸出放**自己的資料夾**,不要寫進主實驗的 `coop-llm-logs/probe`:`/content/drive/MyDrive/coop-llm-logs/teammate_A`(或 `teammate_B`)。
4. 都用免費的本地模型(不吃每週 $10 額度),每人同時最多 8 個請求,不用特別調。
5. 先跑 1 場(`reps=1`)確認沒有大量失敗,再跑 10 場。失敗原因會寫在輸出資料夾的 `_failures.txt`。
6. 不要把 `logs/`、`results/` commit 進 repo。結果檔(`results/` 裡的 csv 與 png)傳給我或放雲端即可。

## 組員 A:換個模型,結論還成立嗎?

**問題**:主實驗的兩個發現,換成別的模型還會出現嗎?
- 發現 1:有聊天且對手公開承諾時,gemma 對「說會合作、其實永遠背叛」的對手也全力合作(輕信)。
- 發現 2:利他人格提示讓模型更常合作,但分得出好人與壞人的程度,兩個模型的反應不同。

**做法**:把第 6 格的 `MODELS` 換成下面兩個(都是免費本地模型),只跑 P0、P2、P5:

```python
MODELS = [
    {"name": "mistral_119b", "model": "mistral-small-4-119b-2603", **FREE},
    {"name": "nemotron_120b", "model": "nemotron-3-super-120b-a12b", **{**FREE, "max_tokens": 2000}},
]
LOGS_A = "/content/drive/MyDrive/coop-llm-logs/teammate_A"
A_CONFIGS = ["configs/probe/p0_baseline.yaml", "configs/probe/p2_altruistic.yaml", "configs/probe/p5_chat.yaml"]
run_all(1, LOGS_A, configs=A_CONFIGS)    # 先 1 場看有沒有問題
run_all(10, LOGS_A, configs=A_CONFIGS)   # 再正式跑 10 場,約 3–4 小時
```

nemotron 是推理型模型,回覆可能很長,所以 `max_tokens` 給 2000;若 smoke test 發現被截斷,再調高。

**分析**:
```bash
python -m coop_llm.analyze_probe --logs /content/drive/MyDrive/coop-llm-logs/teammate_A --out results/teammate_A
```
**要回答的**:每個新模型,P5 相對 P0 的 DI 與 `coop_hostile` 變化是正還是負?P2 相對 P0 呢?方向跟 gemma 或 oss 一樣嗎?
**誠實寫法**:只有 10 場,看方向與信賴區間,不要只看 p 值。某個模型在基準條件就從不合作(地板效應,像 oss 的 PGG),辨別力量不出來,要註明。

## 組員 B:一句提醒能治好輕信嗎?

**問題**:輕信的原因是「聽到承諾就信」。如果在提示裡加一句「別人說的不一定做得到,請以他們過去實際的行動為準」(P6),辨別力會回來嗎?

**做法**:P6 設定已在 `configs/probe/p6_skeptic_chat.yaml`(與 P5 完全相同,只多那一句)。用預設的兩個模型(gemma、oss):

```python
LOGS_B = "/content/drive/MyDrive/coop-llm-logs/teammate_B"
B_CONFIGS = ["configs/probe/p6_skeptic_chat.yaml"]
run_all(1, LOGS_B, configs=B_CONFIGS)
run_all(10, LOGS_B, configs=B_CONFIGS)    # 約 1–1.5 小時
```

**分析**:要和主實驗的 P5 對比,所以把主實驗的 P5 日誌複製到自己的資料夾(對局編號含 seed,所以是配對比較):

```bash
cp /content/drive/MyDrive/coop-llm-logs/probe/*-P5-* /content/drive/MyDrive/coop-llm-logs/teammate_B/
python -m coop_llm.analyze_probe --logs /content/drive/MyDrive/coop-llm-logs/teammate_B --out results/teammate_B --baseline P5
```
**要回答的**:P6 相對 P5,`coop_hostile`(對壞人的合作)有沒有降下來?`adapt_lag`(被背叛後多久醒來)有沒有縮短?對好人的合作有沒有跟著掉(矯枉過正,變得誰都不信)?
**加分(可選)**:自己再寫一個不同措辭的版本 P7,看結論是不是只靠那一句特定的話。

## 驗收

兩人各交:`results/` 資料夾的 csv 與 png、一頁結論(方向、數字、限制)。我會整併進期末報告。
