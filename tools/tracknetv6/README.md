# 重算 TrackNetv6 羽球示例

筆記使用合成球場、固定稀疏教學權重和一次完整的 CPU float32 前向傳播。它示範 [TrackNetV6 Beta](https://github.com/Gi-gigi/TrackNetV6/tree/9a6e4b0443abe11edb52cf3a0297f49dafc17f11/TrackNet-main) 的推論結構。作者的概念圖和示範程式有差異，這份實作跟隨程式。結果不代表作者預訓練模型的表現。

用 Python 3.14，在專案根目錄執行以下 PowerShell 指令。只有重算資料才需要這些套件，MkDocs 建置會直接複製已提交的圖和數值。

```powershell
python -m venv .venv/tn-cpu
.venv/tn-cpu/Scripts/python.exe -m pip install -r tools/tracknetv6/requirements.txt
.venv/tn-cpu/Scripts/python.exe -m unittest discover -s tools/tracknetv6 -v
.venv/tn-cpu/Scripts/python.exe tools/tracknetv6/generate.py
node --test tests/tracknetv6*.test.mjs
```

- `court.py` 畫出三張 1280×720 BGR 影像。座標只控制輸入和閱讀時的取樣區。模型只讀像素。
- `forward.py` 使用 PyTorch 的功能式運算，逐項建立權重。沒有下載預訓練檔。第一個卷積跨三幀相減，其餘權重可查閱各層的 `diagonal` 呼叫與顯式賦值。Haar 使用正交濾波器的和差等價式。最後一個卷積從四階分數圖讀出三幀的 logits。
- `book.py` 在完整計算後記錄以第二幀為主的切片。每個卷積從三個窗口重建所選輸出欄的內積，核對 PyTorch 的結果。卷積輸出通道 1 的非零項均保留。
- `generate.py` 寫入筆記目錄的 PNG 與 `trace.json`，不產生權重檔。不同平台和數學函式庫可能造成末位小數差異。

範例三個框的中心分別是 (217,145)、(243,164)、(269,183)。這是熱圖通過嚴格大於 0.5 的門檻後，面積最大外接矩形的中心。沒有通過門檻的像素時，回傳空結果。測試也會比較無球、平移與時間反轉後的輸出。

網站驗收可用已安裝 Playwright 的 Python 與 Chrome 執行 `python tests/tracknetv6_browser.py https://chioujryu.github.io/ai-notes-mkdocs/`，或把網址換成本機 MkDocs 預覽首頁。
