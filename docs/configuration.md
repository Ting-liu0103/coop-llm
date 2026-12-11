# 模型設定

模型於 YAML 檔中宣告,預設範本為 `configs/models.yaml`。金鑰僅以環境變數提供,不寫入任何檔案。

## 欄位

| 欄位 | 說明 |
|---|---|
| `name` | 於日誌與檔名中使用,限英數字與底線 |
| `provider` | `openai_compat`、`anthropic` 或 `mock` |
| `model` | 模型識別字串 |
| `base_url` | OpenAI 相容服務的位址 |
| `api_key_env` | 存放金鑰的環境變數名稱 |
| `max_concurrent` | 同時進行的請求數上限 |
| `rpm` | 每分鐘請求數上限(選用) |
| `max_tokens` | 單次回覆的 token 上限;推理型模型的思考內容亦計入 |
| `max_tokens_param` | 需使用 `max_completion_tokens` 的模型設定此欄位 |
| `temperature` | 預設 0.7;設為 `null` 時不傳送 |
| `timeout`、`attempts` | 請求逾時秒數(預設 180)與最大嘗試次數(預設 8) |

限速器對每一次請求(含重試)計數。僅重試暫時性錯誤(429 限速與排隊逾時、5xx、連線錯誤),並遵循 `Retry-After`;金鑰錯誤與額度用盡不重試。

## 長庚大學 MercuryAPI

MercuryAPI 提供 OpenAI 相容介面。本地部署的開放權重模型不計入額度,不受每分鐘次數限制,每位使用者同時最多 8 個請求;付費模型有每分鐘與每週額度限制。同時請求數為帳號共用,因此多個模型應依序執行(`--only-model`)。

```yaml
models:
  - {name: oss_120b,  provider: openai_compat, model: gpt-oss-120b,
     base_url: "https://air.cgu.edu.tw/mercuryapi/v1", api_key_env: MERCURY_API_KEY,
     max_concurrent: 8, max_tokens: 2000}
  - {name: gemma_26b, provider: openai_compat, model: gemma-4-26b-a4b-it,
     base_url: "https://air.cgu.edu.tw/mercuryapi/v1", api_key_env: MERCURY_API_KEY,
     max_concurrent: 8, max_tokens: 1200}
```

經由金鑰送出的請求內容會被匿名保存供研究,請勿傳送機密資料。

## 執行

```bash
export MERCURY_API_KEY=...
python -m coop_llm.runner --condition configs/probe/p0_baseline.yaml \
    --models configs/models.yaml --only-model gemma_26b --reps 20 --out logs/probe --concurrency 8
```

| 參數 | 說明 |
|---|---|
| `--only-model NAME` | 只執行指定模型 |
| `--reps N` | 每格重複次數 |
| `--start-rep N` | 自第 N 場起,用於追加重複 |
| `--concurrency K` | 同時進行的場數 |
| `--dry-run` | 使用 mock 模型,不連網 |
