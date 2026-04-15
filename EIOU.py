import torch

def box_cxcywh_to_xyxy(x):
    x_c, y_c, w, h = x.unbind(-1)
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h),
         (x_c + 0.5 * w), (y_c + 0.5 * h)]
    return torch.stack(b, dim=-1)

def box_area(boxes):
    return (boxes[:, 2] - boxes[:, 0]).clamp(min=0) * (boxes[:, 3] - boxes[:, 1]).clamp(min=0)

def eiou(boxes1, boxes2):
    """
    计算EIoU矩阵，boxes1和boxes2为 [N, 4]，xyxy格式
    返回形状为 [N1, N2] 的EIoU值矩阵
    """

    # boxes1、boxes2形状分别为 [N1, 4] 和 [N2, 4]
    N1 = boxes1.shape[0]
    N2 = boxes2.shape[0]

    # 计算面积
    area1 = box_area(boxes1)  # [N1]
    area2 = box_area(boxes2)  # [N2]

    # 计算相交区域左上和右下坐标，broadcast后形状[N1, N2, 2]
    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])  # [N1, N2, 2]
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])  # [N1, N2, 2]

    wh = (rb - lt).clamp(min=0)  # 交集宽高 [N1, N2, 2]
    inter = wh[:, :, 0] * wh[:, :, 1]  # 交集面积 [N1, N2]

    union = area1[:, None] + area2 - inter
    iou = inter / union.clamp(min=1e-7)  # 避免除零

    # 包围盒C，包含boxes1和boxes2的最小外接矩形
    lt_c = torch.min(boxes1[:, None, :2], boxes2[:, :2])  # [N1, N2, 2]
    rb_c = torch.max(boxes1[:, None, 2:], boxes2[:, 2:])  # [N1, N2, 2]
    wh_c = (rb_c - lt_c).clamp(min=1e-7)  # 包围盒宽高
    c2 = wh_c[:, :, 0] ** 2 + wh_c[:, :, 1] ** 2  # 对角线长度平方

    # 中心点坐标
    center1 = (boxes1[:, :2] + boxes1[:, 2:]) / 2  # [N1, 2]
    center2 = (boxes2[:, :2] + boxes2[:, 2:]) / 2  # [N2, 2]

    # 中心点距离平方
    center_dist = ((center1[:, None, :] - center2) ** 2).sum(-1)  # [N1, N2]

    # 宽高
    w1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0)
    h1 = (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    w2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0)
    h2 = (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)

    # 宽高差平方
    cw = (w1[:, None] - w2) ** 2  # [N1, N2]
    ch = (h1[:, None] - h2) ** 2  # [N1, N2]

    # EIoU计算公式
    eiou = iou - (center_dist / c2) - (cw / c2) - (ch / c2)

    # 保证eiou范围在[-1,1]之间
    eiou = eiou.clamp(min=-1.0, max=1.0)

    return eiou
