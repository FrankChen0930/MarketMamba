# 每日參考線公開資料契約（F4，schema_version 2）

這是 `live-results` 分支用的靜態資料目錄；產生器預設只建立本機資料包；夜間編排的明確 release 模式才會 commit／push，不部署。僅供研究與模擬參考，**非投資建議**。狀態為 `REFERENCE_ONLY / UNMERGED / NOT_DEPLOYED / NOT_ACCEPTED`，完成工程不等於 Human acceptance。

產生器：`tools/live_reference_publish.py`。固定輸出位置 `/home/frank/projects/MarketMamba/.artifacts/live-reference/publish/`。輸入為指定 private root 的不可變 daily results 及 `paper/ledger.json`。公開投影逐欄白名單，不複製 private JSON；不得公開特徵、營收、TEJ 欄位、原始來源值或私有路徑。日曆只公開政策、檔名及 SHA。

| 相對路徑 | 下方 JSON Schema 的 `$defs` |
| --- | --- |
| `data/reference/latest.json` | `latest` |
| `data/reference/daily/YYYY-MM-DD.json` | `daily` |
| `data/reference/paper/nav.json` | `nav` |
| `data/reference/paper/holdings.json` | `holdings` |
| `data/reference/paper/trades.json` | `trades` |
| `data/reference/status.json` | `status` |

`date` 是訊號使用的收盤日；`generated_at` 是實際產生時間（含時區），不是歷史預定時間。`rank` 為三 seed 秩平均排序，分數相同時代號升冪。`data_gaps` 是缺來源種類數，私有產物保留來源名稱；計數不代表品質或可成交保證。`tradable` 採近 20 個有效價格交易日平均還原收盤×成交股數 ≥ 1,000 萬、當日還原收盤 ≥ 10 元。`amount_proxy=adjusted_close_x_volume`，除息股可能低估。

來源 gate 為來源全體當日列數 ≥ 前 20 交易日中位數 80%；週／月頻使用原 helper 允許的最新期，macro 內嵌欄位優先於 standalone fallback；缺前 20 日、整源或當日資料則 BLOCKED。個股缺列不縮股票池，特徵仍由原 helper／materializer 處理；F2 的舊 strict 診斷函式保留，不作本參考線 admission。

日曆為週一至五扣官方休市，已有實際價格的補班交易日納入。2026 使用 window34 known_closures 與快取官方年度表，2027 使用 TWSE roc116 快取；開始／最後交易日不列休市。適用年度外 STOP，臨時全市場缺日依實際價格日順延。

模擬本金 100 萬，前 30 檔等權，允許零股，每 20 個實際交易日換股。訊號準時於 t+1 開盤模擬成交；遲到與補跑只能在實際產生後第一個尚未開盤交易日成交（09:00 當下已遲到），不得回填。多個訊號同時可用時取最新收盤日。策略和同可交易宇宙等權基準各自維持現金及股數，成本相同：每邊佣金 0.1425%、每邊滑價 0.1%、賣方稅 0.3%。買入等權預算包含佣金；賣出先扣稅費，再分配剩餘現金。換股採先全賣再等權買入；未列最低佣金。

缺開盤價不虛構買賣，原持股保留、未能買入的預算留現金，等權可能暫時偏離。收盤缺價依 tradability T6 `last_close` 的既有保守約定：第一個缺收盤日先按最後觀測收盤估值，再永久模擬退出為現金（含成本）；退出日記在缺價被觀測之日，避免事後重寫前日帳本。這是歷史敏感度約定，不能當作實際成交證據；沒有合格最後收盤即 STOP。沒有公司行動現金流／完整下市狀態，還原價收益不代表原始股數帳戶。

`PENDING_OPEN` 的 NAV／持股／成交為空，`pending_open` 表示第一個可成交日；沒有合格訊號是 `BLOCKED_NO_SIGNALS`，不得冒稱待建倉。`ACTIVE` 才有 `paper_start_date`。NAV 每日收盤估值，以本金計起始報酬。每次重播完整不可變訊號到 as-of，逐日執行與直接重建的 NAV／成交一致；輸入 identity 只存私有帳本。相同內容不重寫檔案。更新資料時先完成全部檔案再由協調者發布，讀者應一起取得同次資料包；本工具不提供跨檔交易式可見性。

以下 schema 以 `$ref: "#/$defs/<對應名稱>"` 驗證各檔。日期／時區 format 需啟用驗證器的 format checker。


## v2 讀取與大小邊界

v2 與 v1 逐列公開格式不相容，前端必須依 `schema_version` 分流；私有 result.json 與 `live_reference.public_projection` 的 v1 介面保持原狀，既有相容測試保留。公開包全檔版本為2；舊的不可變私有歷史不改寫。

每日檔頭集中 date、model_id、generated_at、late、amount_proxy、calendar_source。rows 的 stock_id、name、rank、percentile、tradable、data_gaps 為等長陣列；第 i 列由各陣列第 i 個元素還原，排序依 rank、stock_id。percentile 四位小數精度（JSON 數字不補尾零）；未知值為 null。每日 UTF-8 緊湊 JSON 上限150,000 bytes，超過即 STOP，不截斷股票池。latest 同格式另加 top30（可交易前30檔之 stock_id、name、rank）；沒有成功訊號時 date／model_id／generated_at／late／calendar_source 為 null，陣列為空。

BLOCKED 日 daily 欄式陣列為空；latest 保留最新成功日，不能把舊日當當日成功。消費者必須先讀 status：reference_status=BLOCKED 與 reasons（受限原因碼，不公開例外訊息或私有路徑）。無訊號時也使用 BLOCKED／NO_SIGNALS。只有全包生成及驗證完成才可發布；日更與復原見 [夜間操作](live-reference-nightly.md)。

名稱為展示 metadata，優先使用 repo 公開 `app/backend/ticker_mapping.json`（去除 `.TW`／`.TWO` 後綴），缺項唯讀使用既有正式 `Data/processed_v6/stock_info.parquet` 的 `stock_id`／`stock_name`（有日期時採最新有效名稱），再保留既有非空 row.name；仍未知為空字串，不推定名稱。這不是歷史 PIT 名稱認證，不影響排序／可交易性。私人每日結果與 ledger 不覆寫；公開投影可於重新 publish 時補名稱。

schema v2 向後相容新增：holdings／trades 的 row.name；daily／latest／holdings／trades 的 `missing_name_count`（該檔缺名列數，交易同代號多筆逐筆計）。舊 v2 可省略新增欄位；新產生器固定輸出並自驗計數。status 新增 `last_rebalance_date`，僅投影 ledger REBALANCE event 的最後日期，無 event 為 null。前端僅在日曆身份相符時依 20 交易日政策推估下次換股，非成交承諾；臨時休市與補班日仍屬未知。

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "$defs": {
    "date": {"type": "string", "format": "date"},
    "nullableDate": {"anyOf": [{"$ref": "#/$defs/date"}, {"type": "null"}]},
    "calendar": {"type": "object", "additionalProperties": false, "required": ["policy", "files", "supported_years"], "properties": {"policy": {"const": "weekday_minus_official_closures_observed_makeup"}, "supported_years": {"const": [2026, 2027]}, "files": {"type": "array", "items": {"type": "object", "additionalProperties": false, "required": ["name", "sha256"], "properties": {"name": {"type": "string", "pattern": "^[^/\\\\]+$"}, "sha256": {"type": "string", "pattern": "^[a-f0-9]{64}$"}}}}}},
    "daily": {"type": "object", "additionalProperties": false, "required": ["schema_version", "date", "model_id", "generated_at", "late", "amount_proxy", "calendar_source", "rows"], "properties": {"schema_version": {"const": 2}, "date": {"$ref": "#/$defs/nullableDate"}, "model_id": {"type": ["string", "null"]}, "generated_at": {"type": ["string", "null"], "format": "date-time"}, "late": {"type": ["boolean", "null"]}, "amount_proxy": {"const": "adjusted_close_x_volume"}, "calendar_source": {"anyOf": [{"$ref": "#/$defs/calendar"}, {"type": "null"}]}, "rows": {"type": "object", "additionalProperties": false, "required": ["stock_id", "name", "rank", "percentile", "tradable", "data_gaps"], "properties": {"stock_id": {"type": "array", "items": {"type": "string"}}, "name": {"type": "array", "items": {"type": "string"}}, "rank": {"type": "array", "items": {"type": "integer", "minimum": 1}}, "percentile": {"type": "array", "items": {"type": ["number", "null"], "minimum": 0, "maximum": 1}}, "tradable": {"type": "array", "items": {"type": "boolean"}}, "data_gaps": {"type": "array", "items": {"type": "integer", "minimum": 0}}}}, "missing_name_count": {"type": "integer", "minimum": 0}}},
    "navRow": {"type": "object", "additionalProperties": false, "required": ["date", "nav", "benchmark_nav", "return_since_inception", "benchmark_return_since_inception"], "properties": {"date": {"$ref": "#/$defs/date"}, "nav": {"type": "number", "minimum": 0}, "benchmark_nav": {"type": "number", "minimum": 0}, "return_since_inception": {"type": "number"}, "benchmark_return_since_inception": {"type": "number"}}},
    "holdingRow": {"type": "object", "additionalProperties": false, "required": ["book", "stock_id", "shares", "market_value"], "properties": {"book": {"enum": ["strategy", "benchmark"]}, "stock_id": {"type": "string"}, "shares": {"type": "number", "exclusiveMinimum": 0}, "market_value": {"type": "number", "exclusiveMinimum": 0}, "name": {"type": "string"}}},
    "tradeRow": {"type": "object", "additionalProperties": false, "required": ["book", "date", "stock_id", "side", "shares", "price", "notional", "commission", "tax", "reason", "signal_date"], "properties": {"book": {"enum": ["strategy", "benchmark"]}, "date": {"$ref": "#/$defs/date"}, "stock_id": {"type": "string"}, "side": {"enum": ["BUY", "SELL"]}, "shares": {"type": "number", "exclusiveMinimum": 0}, "price": {"type": "number", "exclusiveMinimum": 0}, "notional": {"type": "number", "minimum": 0}, "commission": {"type": "number", "minimum": 0}, "tax": {"type": "number", "minimum": 0}, "reason": {"enum": ["REBALANCE", "T6_LAST_CLOSE"]}, "signal_date": {"$ref": "#/$defs/nullableDate"}, "name": {"type": "string"}}},
    "nav": {"type": "object", "additionalProperties": false, "required": ["schema_version", "rows"], "properties": {"schema_version": {"const": 2}, "rows": {"type": "array", "items": {"$ref": "#/$defs/navRow"}}}},
    "holdings": {"type": "object", "additionalProperties": false, "required": ["schema_version", "rows"], "properties": {"schema_version": {"const": 2}, "rows": {"type": "array", "items": {"$ref": "#/$defs/holdingRow"}}, "missing_name_count": {"type": "integer", "minimum": 0}}},
    "trades": {"type": "object", "additionalProperties": false, "required": ["schema_version", "rows"], "properties": {"schema_version": {"const": 2}, "rows": {"type": "array", "items": {"$ref": "#/$defs/tradeRow"}}, "missing_name_count": {"type": "integer", "minimum": 0}}},
    "policy": {"type": "object", "additionalProperties": false, "properties": {"initial_capital": {"const": 1000000}, "top_n": {"const": 30}, "rebalance_sessions": {"const": 20}, "fractional_shares": {"const": true}, "commission": {"const": 0.001425}, "sell_tax": {"const": 0.003}, "slippage": {"const": 0.001}, "amount_proxy": {"const": "adjusted_close_x_volume"}, "missing_price_policy": {"const": "T6_LAST_CLOSE_FIRST_UNAVAILABLE_CLOSE"}, "evidence_class": {"const": "REFERENCE_PAPER_CURRENT_VINTAGE_NOT_EXECUTABLE_NOT_PIT_CERTIFIED"}}},
    "status": {"type": "object", "additionalProperties": false, "required": ["schema_version", "reference_status", "latest_signal_date", "paper_status", "paper_as_of", "paper_start_date", "pending_open", "signal_count", "late_signal_count", "evidence_class", "amount_proxy", "policy", "disclaimer", "reasons"], "properties": {"schema_version": {"const": 2}, "reference_status": {"enum": ["OK", "BLOCKED", "BLOCKED_NO_SIGNALS"]}, "latest_signal_date": {"$ref": "#/$defs/nullableDate"}, "paper_status": {"enum": ["ACTIVE", "PENDING_OPEN", "BLOCKED_NO_SIGNALS", "BLOCKED_NO_LEDGER"]}, "paper_as_of": {"$ref": "#/$defs/nullableDate"}, "paper_start_date": {"$ref": "#/$defs/nullableDate"}, "pending_open": {"$ref": "#/$defs/nullableDate"}, "signal_count": {"type": "integer", "minimum": 0}, "late_signal_count": {"type": "integer", "minimum": 0}, "evidence_class": {"const": "REFERENCE_ONLY_CURRENT_VINTAGE_NOT_PIT_CERTIFIED"}, "amount_proxy": {"const": "adjusted_close_x_volume"}, "policy": {"$ref": "#/$defs/policy"}, "disclaimer": {"const": "僅供研究與模擬參考，非投資建議。"}, "reasons": {"type": "array", "items": {"type": "string"}}, "last_rebalance_date": {"$ref": "#/$defs/nullableDate"}}},
    "latest": {"type": "object", "additionalProperties": false, "required": ["schema_version", "date", "model_id", "generated_at", "late", "amount_proxy", "calendar_source", "rows", "top30"], "properties": {"schema_version": {"const": 2}, "date": {"$ref": "#/$defs/nullableDate"}, "model_id": {"type": ["string", "null"]}, "generated_at": {"type": ["string", "null"], "format": "date-time"}, "late": {"type": ["boolean", "null"]}, "amount_proxy": {"const": "adjusted_close_x_volume"}, "calendar_source": {"anyOf": [{"$ref": "#/$defs/calendar"}, {"type": "null"}]}, "rows": {"type": "object", "additionalProperties": false, "required": ["stock_id", "name", "rank", "percentile", "tradable", "data_gaps"], "properties": {"stock_id": {"type": "array", "items": {"type": "string"}}, "name": {"type": "array", "items": {"type": "string"}}, "rank": {"type": "array", "items": {"type": "integer", "minimum": 1}}, "percentile": {"type": "array", "items": {"type": ["number", "null"], "minimum": 0, "maximum": 1}}, "tradable": {"type": "array", "items": {"type": "boolean"}}, "data_gaps": {"type": "array", "items": {"type": "integer", "minimum": 0}}}}, "top30": {"type": "array", "maxItems": 30, "items": {"type": "object", "additionalProperties": false, "required": ["stock_id", "name", "rank"], "properties": {"stock_id": {"type": "string"}, "name": {"type": "string"}, "rank": {"type": "integer", "minimum": 1}}}}, "missing_name_count": {"type": "integer", "minimum": 0}}}
  }
}
```
