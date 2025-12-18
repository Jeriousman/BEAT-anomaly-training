import json, glob, os
target = "booth"

clses = ["right", "left","center"]

def imgs(root, subdir): 
    return sorted(glob.glob(os.path.join(root, subdir, "**", "*.jpg"), recursive=True))

def make_records(paths, cls_name, anomaly_flag):
    """경로 리스트를 dict 형태로 변환"""
    return [
        {
            "img_path": p,
            "mask_path": "",       # 픽셀평가 안 쓰면 빈 문자열 유지
            "cls_name": cls_name,
            "specie_name": "",
            "anomaly": anomaly_flag   # 정상=0, 이상=1
        }
        for p in paths
    ]
class_li = []
train_dict = dict()
test_dict = dict()
for clss in clses:
    root = f"{target}/{clss}"
    class_li.append(clss)
    train_dict.update({clss: make_records(imgs(root, "train/good"), clss, 0)})
    test_dict[clss] = (
        make_records(imgs(root, "test/good"), clss, 0)
        + make_records(imgs(root, "test/anomaly"), clss, 1))

    meta = {
        "name": target,
        "classes": class_li,
        "train": train_dict,
        "test": test_dict
        # ground_truth 블록은 픽셀 평가 시 추가
    }
    

os.makedirs(f"{target}", exist_ok=True)
with open(f"{target}/meta.json", "w") as f:
    json.dump(meta, f, indent=2)
print(f"Wrote {target}/meta.json")
