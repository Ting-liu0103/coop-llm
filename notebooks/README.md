# Colab 筆記本

每份筆記本皆為「全部執行」即可:設定 `MERCURY_API_KEY`(Colab 密鑰)後,自動掛載 Google Drive、先執行 1 場確認、再執行至指定場數並分析。中斷後重新執行會接續。

| 筆記本 | 用途 | 條件 / 模型 | 每格場數 |
|---|---|---|---|
| [colab_run.ipynb](colab_run.ipynb) | 主實驗 | P0–P5;gemma、gpt-oss | 20 |
| [teammate_A.ipynb](teammate_A.ipynb) | 換模型重現 | P0、P2、P5;mistral、nemotron | 10 |
| [teammate_A_ceiling.ipynb](teammate_A_ceiling.ipynb) | 天花板檢驗 | P0、P1、P5、P10;gemma | 20 |
| [teammate_B.ipynb](teammate_B.ipynb) | 提醒的效果 | P0、P5、P6、P7;gemma、gpt-oss | 20 |
| [teammate_B_wording.ipynb](teammate_B_wording.ipynb) | 提醒換說法 | P8、P9;gemma | 20 |

條件定義見 [docs/extensions.md](../docs/extensions.md)。
