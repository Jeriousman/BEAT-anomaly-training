import os
from PIL import Image

target_dir = "/home/sdt/Workspace/dykim/beat/anomaly_detection/ader/data/booth/center/train/good/"

def is_valid_image(path):
    try:
        with Image.open(path) as img:
            img.verify()  # 파일 헤더/구조 검사
        return True
    except Exception as e:
        return False

if __name__ == "__main__":
    jpg_files = [
        os.path.join(target_dir, f)
        for f in os.listdir(target_dir)
        if f.lower().endswith(".jpg")
    ]

    print(f"총 JPG 파일 개수: {len(jpg_files)}")

    corrupted = []

    for f in jpg_files:
        if not is_valid_image(f):
            corrupted.append(f)

    if corrupted:
        print("\n❌ 손상된 JPG 파일 목록:")
        for c in corrupted:
            print(c)
    else:
        print("\n✅ 모든 JPG 파일이 정상적으로 열립니다!")
