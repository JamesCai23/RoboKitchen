from robokitchen.tasks.skillet_mix import DT

# Shot boundaries in seconds of physical time. No interpolation across edits.
SHOTS = [
    (0, 1.2, "橄榄油", "oil"),
    (4, 5.8, "西葫芦入锅", "drop"),
    (9, 10.1, "黑胡椒", "season"),
    (11, 12.8, "翻炒", "top"),
    (209, 210.8, "盛出前", "macro"),
    (214, 215.4, "暂存", "reserve"),
    (220, 221.8, "黄油与洋葱", "onion"),
    (224, 225.8, "炒香", "top"),
    (340, 341.9, "白蘑菇入锅", "drop"),
    (343, 344.8, "翻炒", "top"),
    (610, 611.5, "蒜末", "season"),
    (614, 615.3, "香草", "season"),
    (623, 624.8, "蘑菇上色", "macro"),
    (640, 641.8, "西葫芦回锅", "drop"),
    (642, 643.8, "混炒", "top"),
    (702, 704.2, "加蔬菜高汤", "pour"),
    (706, 707.8, "翻匀", "macro"),
    (786, 787.8, "收汁", "top"),
    (824, 825.8, "装盘", "plate"),
    (827, 829.9, "出锅", "hero"),
]


def edit():
    return [
        (i, k)
        for i, (start, end, _, _) in enumerate(SHOTS)
        for k in range(round(start / DT), round(end / DT))
    ]
