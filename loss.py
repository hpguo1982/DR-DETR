import json
import matplotlib.pyplot as plt

# ====== 1. 读取日志文件 ======
log_file = "/home/chensen/rtdetr_pytorch2-83.7/tools/log.txt"

epochs = []
cls_loss = []         # train_loss_vfl
bbox_loss = []        # train_loss_bbox
giou_loss = []        # train_loss_giou
total_bbox_loss = []  # bbox + giou

with open(log_file, "r") as f:
    for line in f:
        if line.strip() == "":
            continue
        data = json.loads(line)

        epochs.append(data["epoch"])
        cls_loss.append(data["train_loss_vfl"])
        bbox_loss.append(data["train_loss_bbox"])
        giou_loss.append(data["train_loss_giou"])
        total_bbox_loss.append(data["train_loss_bbox"] + data["train_loss_giou"])


# ====== 2. 绘制分类损失（raw）=====
plt.figure(figsize=(8,5))
plt.plot(epochs, cls_loss, label="Classification Loss", linewidth=2)
plt.xlabel("Epoch")
plt.ylabel("Classification Loss")
plt.title("Classification Loss Curve")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()


# ====== 3. 绘制边框损失（raw）=====
plt.figure(figsize=(8,5))
plt.plot(epochs, total_bbox_loss, label="BBox Loss", linewidth=2)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Bounding Box Loss Curve")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
