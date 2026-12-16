# 重算 Multi-stream TCN 的兩段步行

使用 Python 3.14、CPU PyTorch 2.15 和 NumPy 2.5，從專案根目錄執行下列指令。建站時 MkDocs 直接複製產生的 JSON。

```powershell
python -m unittest discover -s tools/multistream_tcn -v
python tools/multistream_tcn/generate.py
```

兩次前向傳播都依照 [Saeed 等人的論文圖 3](https://arxiv.org/pdf/1808.08766#page=4) 選用全域最大池化、串接與共享全連接層。輸出展示順序取自圖 5。卷積採用 VALID、步幅 2、每個輸入通道一個時間濾波器，偏置加在逐點卷積後。推論關閉 Dropout。這些可重算的稀疏教學權重只為了追蹤訊號的去向，分數無法用來評估論文模型。

- 合成步頻為 1.8 Hz，加速度含重力，單位 m/s²。角速度單位為 rad/s。B 只在 MFCC 的第 0–64、100–168、206–277、326–397 幀加入模擬談話的變化，編號從 0 開始。
- 手機狀態採 [ExtraSensory 教學 In[38]](https://extrasensory.ucsd.edu/intro2extrasensory/intro2extrasensory.html) 的 183–208 和 217–224 欄。情境是早上八點，時段 6–12 和 3–9 同時有效。程式在背景執行，充電來源未回報，電池正在放電，沒有打電話，鈴聲正常，網路為行動數據。
- 每個張量以 `shape` 記錄完整尺寸。時間序列排列為 [批次, 時間, 通道]。數值為 float64，最後一軸變動最快。`v` 存 A 的全部元素，兩段有差異時另存 B 的 `b`。權重 `nz` 僅存 [攤平索引, 非零值]，其餘元素全為 0。
- 測試從 JSON 還原所有張量，用 NumPy 滑動視窗獨立核對 PyTorch 群組卷積，再重算每一步矩陣乘法、偏置、啟動、池化、拼接與 51 個分數。跨平台運算可能在末位小數有差異。
