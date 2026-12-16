# Foundations

## Losses ｜ 從模型輸出到損失值

如果模型答錯一次，我們該扣多少分？這十堂課從不同任務出發，帶你把輸出頭的特徵一步步算成 Loss。建議從第一課開始。每篇都能切換兩組算例、點架構圖跳到計算步驟，對照完整的手算矩陣與實際模型尺寸。

### 01　Cross Entropy

[手機外殼只有一個主判定，怎麼衡量猜錯的代價？](losses/cross-entropy/index.html)

交叉熵、CE、LogSoftmax、NLL

### 02　Binary Cross Entropy

[信用卡交易有幾種風險，能同時勾選嗎？](losses/bce-loss/index.html)

二元交叉熵、BCE、BCEWithLogitsLoss

### 03　Focal Loss

[少數詐欺交易如何不被大量正常交易淹沒？](losses/focal-loss/index.html)

焦點損失、類別不平衡

### 04　Dice / IoU Loss

[刮痕只占幾個像素，應該怎麼量重疊？](losses/dice-iou-loss/index.html)

Soft Dice、IoU、Jaccard、分割

### 05　MSE / MAE / Huber

[一筆塞車的外送訂單會影響多少？](losses/mse_mae-loss/index.html)

均方誤差、平均絕對誤差、Huber Loss

### 06　CIoU / DFL

[包裹的框對了，邊界的機率分布也對了嗎？](losses/ciou-dfl/index.html)

Complete IoU、Distribution Focal Loss、YOLO

### 07　InfoNCE / CLIP / SigLIP

[一雙紅色運動鞋，如何配上正確的商品描述？](losses/clip-siglip/index.html)

對比學習、圖文檢索、SigLIP 2

### 08　DPO / SimPO

[兩個回答長短不同，如何給人類偏好的那一個評分？](losses/dpo-simpo/index.html)

Direct Preference Optimization、偏好學習

### 09　Flow Matching

[一張有雜訊的圖片，往哪個方向移動才對？](losses/flow-matching/index.html)

流匹配、Rectified Flow、速度回歸

### 10　Gram Anchoring

[不靠人工標籤，怎麼保住圖塊之間的關係？](losses/gram-anchoring/index.html)

DINOv3、Gram Loss、自監督學習
