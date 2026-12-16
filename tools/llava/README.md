# 重算 LLaVA 的兩盞燈

這份教材依照 [LLaVA-1.5-7B 原始設定](https://huggingface.co/liuhaotian/llava-v1.5-7b/blob/main/config.json) 和 [CLIP ViT-L/14-336](https://huggingface.co/openai/clip-vit-large-patch14-336/blob/main/config.json) 保留張量維度及層數。影像是程式繪製的，權重是為這個構圖和詞彙設計的稀疏教學參數。請勿把結果當成預訓練模型的測試成績。

## 在 Windows 重算

在專案根目錄使用 PowerShell 與 Python 3.14。分詞表取自[作者發行的 tokenizer.model](https://huggingface.co/liuhaotian/llava-v1.5-7b/blob/main/tokenizer.model)，程式讀取前核對 SHA-256。若已有符合 requirements.txt 的 CPU 環境，可直接用該環境的 Python。產生檔案後，MkDocs 不依賴這些套件。

```powershell
python -m venv .venv/llava-cpu
.venv/llava-cpu/Scripts/python.exe -m pip install -r tools/llava/requirements.txt
curl.exe -fLsS --retry 3 https://huggingface.co/liuhaotian/llava-v1.5-7b/resolve/main/tokenizer.model -o .venv/llava-tokenizer.model
.venv/llava-cpu/Scripts/python.exe -m unittest discover -s tools/llava -v
.venv/llava-cpu/Scripts/python.exe tools/llava/generate.py
node --test tests/llava*.test.mjs
```

- `scene.py` 產生兩張等色量的 RGB 影像。原圖 672 × 448，依照 [pad 模式](https://github.com/haotian-liu/LLaVA/blob/main/llava/mm_utils.py) 補邊。使用 PyTorch 抗鋸齒雙三次縮放。
- `vision.py` 把圖塊中心的紅綠差與固定的左右位置表分開編碼。第 23 層狀態去掉 CLS 後經兩層 MLP 送往語言模型。第 24 層供比較。
- `decoder.py` 按 [llava_v1 提示格式](https://github.com/haotian-liu/LLaVA/blob/main/llava/conversation.py) 分詞。方向詞決定查找方向。顏色詞的嵌入啟用停止特徵，第二輪仍由全詞表決定輸出。兩輪共用權重。測試另外把 left 換成 right，並以不使用快取的整段重算核對第二輪分數。
- `workbook.py` 只在匯出講義時取切片。線性層從非零係數組出小核心，乘完再放回原尺寸，其餘乘積皆為零。Q、K、V、注意力與快取保留全部頭、位置和欄位。運算使用 CPU float32，輸出詞表 Softmax 用 float64。平台差異可能影響末位小數。
- `generate.py` 把兩次推論的圖片、336 像素縮圖與數值寫入網站筆記目錄。JSON 依章節、層、算式組排列，shape 為切片前的尺寸，at 列出可見的位置，v 為顯示值。原始分詞表和模型權重檔不隨頁面發布。

瀏覽器測試使用已安裝 Playwright 的 Python 和 Chrome。執行 `python tests/llava_browser.py https://chioujryu.github.io/ai-notes-mkdocs/`，也可以將網址換成本機建置的首頁。
