# 從投籃實拍重算 VideoMAE ViT-B

[互動筆記](https://chioujryu.github.io/ai-notes-mkdocs/video/videomae/)用 16 幀影片做一次完整的自監督重建。CPU 以 float32 跑完 12 層編碼器與 4 層解碼器後，匯出矩陣切片、注意力及圖像。網頁只讀取靜態教材，MkDocs 和瀏覽器都不載入模型。

## 1. 取得固定影片與權重，驗算取樣和遮罩

在專案根目錄用 PowerShell 和 Python 3.14 執行。原片和權重留在已忽略的 `.venv`。下載中斷時可重跑該行，程式在讀取前會驗證檔案雜湊。

```powershell
python -m venv .venv/vmae-cpu
.venv/vmae-cpu/Scripts/python.exe -m pip install -r tools/videomae/requirements.txt
curl.exe -fLsS --retry 4 -C - -A 'AI-Notes-MkDocs/1.0 (https://github.com/chioujryu/ai-notes-mkdocs)' 'https://upload.wikimedia.org/wikipedia/commons/6/6d/Basketball-Shot-Types-and-Shot-Success-in-Different-Levels-of-Competitive-Basketball-pone.0128885.s009.ogv' -o .venv/vmae.ogv
curl.exe -fLsS --retry 4 -C - 'https://huggingface.co/MCG-NJU/videomae-base/resolve/dc740ceda42fce44faed2ea03c6d447db72f6af9/model.safetensors' -o .venv/vmae.safetensors
.venv/vmae-cpu/Scripts/python.exe -m unittest discover -s tools/videomae -p test_clip.py -v
```

- 原片為 Erčulj F、Štrumbelj E（2015），[PLOS ONE S9](https://doi.org/10.1371/journal.pone.0128885.s009) 的 [Commons OGV](https://commons.wikimedia.org/wiki/File:Basketball-Shot-Types-and-Shot-Success-in-Different-Levels-of-Competitive-Basketball-pone.0128885.s009.ogv)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。SHA-1 `2222a49cf594530e8fde36b0b121faec5026b579`。依解碼順序從 0 計數，取 61、65、…、121，保留欄 286 到 1365，全高 1080，以 OpenCV INTER_AREA 縮至 224²，轉 RGB。網頁以抽幀、標記、遮罩和重建方式展示。
- [MCG-NJU/videomae-base](https://huggingface.co/MCG-NJU/videomae-base/blob/dc740ceda42fce44faed2ea03c6d447db72f6af9/model.safetensors) 採 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)。SHA-256 `bc053ca2840a038b1068269a4eec06ca569689e9a1ed9376a5b2b8a111be5290`。使用已轉換的預訓練權重，依[原版程式](https://github.com/MCG-NJU/VideoMAE/blob/main/modeling_pretrain.py)設定所有 LayerNorm 的 ε 為 1e-6。
- [論文](https://arxiv.org/abs/2203.12602)的 tubelet 是 2×16×16 的時空區塊。Tube masking 讓同一空間位置沿著時間一起遮住。[官方遮罩](https://github.com/MCG-NJU/VideoMAE/blob/main/masking_generator.py)先排 20 個可見、176 個遮住，以 NumPy RandomState(42) 打亂一次並重複 8 次。這是教學用的固定取樣與種子，重算不做隨機增強。

## 2. 前向傳播與顯示數值

```powershell
.venv/vmae-cpu/Scripts/python.exe -m unittest discover -s tools/videomae -v
.venv/vmae-cpu/Scripts/python.exe tools/videomae/generate.py
node --test (Get-ChildItem tests -Filter 'videomae*.test.mjs').FullName
```

- 讀取樣本 6 的 (y,x) = (104,95) 和 (104,96)。左邊是可見 token 677，Encoder 列號 70。右邊是遮罩 token 678，Decoder 列號 767，重建輸出列號 607、欄號 384 到 386。
- 將 Conv3D 的核按時間、高、寬、顏色重排後做矩陣乘法。每個 [Transformer Block](https://github.com/MCG-NJU/VideoMAE/blob/main/modeling_finetune.py) 分解為 14 個步驟。關閉 Dropout 和 DropPath，無梯度。兩個注意力查詢分別取第 0 頭的 70 與 767 列，依原始位置放回 8 張 14×14 網格。
- 各章 JSON 的矩陣保留 `shape` 與固定前導軸索引 `at`，`rows`、`cols` 指明二維切片的座標，`v` 存該視窗實值。數值格式化和省略符號只在前端處理。三張 4×4 無損 WebP 依時間由左向右排列，寫入後逐像素核對。重建圖借用計算目標時的均值和標準差把預測換回 RGB，已知像素原樣放回。誤差圖以標準化的 RGB 平方差平均著色，色階上限為 2。
- [目標標準化](https://github.com/MCG-NJU/VideoMAE/blob/main/engine_for_pretraining.py)用樣本標準差加 1e-6。右側像素預測約為 [0.19536626, −0.57068402, −1.02744174]，單點 MSE 約 0.14125262，2,162,688 個值的整體 MSE 約 0.51689553。不同 CPU、影片解碼器及浮點實作可能有末位差異。
- 獨立參照採 Conv3D、融合注意力和 unfold，核對 16 層及最終輸出。僅反相第 678 塊後，所有預測仍完全相同，目標僅第 607 列改變，MSE 約為 0.51859760。

## 3. 網頁驗收

使用已有 MkDocs、Playwright 和 Chrome 的環境。瀏覽器測試涵蓋搜尋及導覽、各步驟與圖面連動、數值精度、三種視窗和實際載入資源的 SHA-256（文字檔忽略 CRLF 差異）。

```powershell
.venv/Scripts/python.exe -m mkdocs build -d .venv/vmae-check
.venv/Scripts/python.exe tests/videomae_browser.py --site .venv/vmae-check --screens .venv/vmae-shots
.venv/Scripts/python.exe tests/videomae_browser.py https://chioujryu.github.io/ai-notes-mkdocs/
```
