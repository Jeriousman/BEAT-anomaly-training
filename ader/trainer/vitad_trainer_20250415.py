import time
import torch
import numpy as np
import os
import json
import logging
import datetime
import xml.etree.ElementTree as ET
import paho.mqtt.client as mqtt
from datetime import datetime
from PIL import Image
from torchvision import transforms
from scipy.ndimage import label, find_objects
import cv2
from PIL import Image, ImageDraw
import shutil
from ._base_trainer import BaseTrainer
from . import TRAINER
from util.metric import get_evaluator

# 로깅 설정
log_file = "inference.log"
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s', filename=log_file, filemode='a')
logger = logging.getLogger(__name__)

# XML 설정 로드
tree = ET.parse('/home/sdt/worksapce/mlmv/anomaly/cenan_left/conf.xml')
root = tree.getroot()
booth_id = root.find('booth_id').text
mqtt_host = root.find('mqtt_url').text
port = int(root.find('port').text)
topic = root.find('topic').text
threshold = float(root.find('threshold').text)

# MQTT 전송 함수 추가
def mqtt_publish(booth_id, topic, host, port, anomaly_flag):
    client = mqtt.Client()
    client.connect(host, port)
    client.loop_start()
    
    message = {
        'anomaly': anomaly_flag,  # 1: 이상 감지, 0: 정상
    }
    
    messageJson = json.dumps(message)
    result = client.publish(topic, messageJson, 1)
    success = result.rc == mqtt.MQTT_ERR_SUCCESS
    
    # 로그 기록
    logger.info(f"[MQTT Publish] Booth: {booth_id} | Topic: {topic} | Message: {messageJson} | Success: {success}")
    
    client.loop_stop()
    client.disconnect()

@TRAINER.register_module
class ViTADTrainer(BaseTrainer):
    def __init__(self, cfg):
        super(ViTADTrainer, self).__init__(cfg)
        self.amp_autocast = lambda: (yield)  # 빈 컨텍스트 매니저 (CPU 전용)
        self.cfg.dist = False
        self.model_name = cfg.model.name if hasattr(cfg, 'model') else "UnknownModel"
        self.checkpoint_path = cfg.logdir if hasattr(cfg, 'logdir') else "UnknownCheckpoint"
        
        # 모델 로드 시 로그 기록
        logger.info(f"[Model Load] Model: {self.model_name} | Checkpoint: {self.checkpoint_path}")
    
    def forward(self, image):
        return self.net(image)

    @torch.no_grad()
    def test(self):

        def setup_temp_dir(self):
            """임시 디렉토리 초기화 및 리셋"""
            if self.master:
                if os.path.exists(self.tmp_dir):
                    shutil.rmtree(self.tmp_dir)
                os.makedirs(self.tmp_dir, exist_ok=True)
            self.reset(isTrain=False)

        def get_latest_images(folder_path, extensions=('png', 'jpg', 'jpeg'), num_files=1):
            """지정된 폴더에서 최신 이미지 파일 경로를 num_files 개 반환"""
            files = [
                os.path.join(folder_path, f)
                for f in os.listdir(folder_path)
                if os.path.isfile(os.path.join(folder_path, f)) and f.lower().endswith(extensions)
            ]
            if not files:
                print("폴더에 이미지 파일이 없습니다.")
                return []
            sorted_files = sorted(files, key=os.path.getmtime, reverse=True)
            return sorted_files[:num_files]

        def preprocess_image(image_path):
            transform = transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            image = Image.open(image_path).convert("RGB")
            return transform(image)

        def visualize_and_save(reference_image, corner_points, test_points, is_any_point_inside, output_dir, output_filename):
            """
            참조 이미지 위에 다각형과 테스트 포인트를 시각화하고 저장합니다.
            내부 포인트가 있다면 붉은색, 아니면 초록색으로 표시합니다.
            비정상 이미지는 output_img_anomaly 폴더에, 정상 이미지는 output_img_normal 폴더에 저장합니다.
            """
            if is_any_point_inside:
                # 이상 영역 중심을 점으로 그리기
                for point in test_points:
                    point_int = (int(point["coord"][0]), int(point["coord"][1]))
                    result = cv2.pointPolygonTest(np.array(corner_points, np.int32), point_int, False)
                    color = (0, 0, 255) if result >= 0 else (0, 255, 0)  # 내부: 빨간색, 외부: 초록색
                    cv2.circle(reference_image, point_int, 10, color, -1)

                # 이상이 있는 경우, 기존 output_img_anomaly 폴더에 저장
                anomaly_output_path = os.path.join(output_dir[0], output_filename)
                cv2.imwrite(anomaly_output_path, reference_image)
                print(f"이상 영역 시각화: {anomaly_output_path}")

            else:
                # 이상 영역이 없으면 점을 찍지 않은 원본 이미지를 output_img_normal 폴더에 저장
                normal_output_path = os.path.join(output_dir[1], output_filename)
                cv2.imwrite(normal_output_path, reference_image)
                print(f"정상 이미지 저장: {normal_output_path}")

        def check_points_in_polygon(test_points, reference_image_path, output_dir="output", output_filename="annotated_image.png"):
            """
            참조 이미지의 네 모서리를 기준으로 다각형을 구성하고,
            테스트 포인트 중 하나라도 내부에 있는지 확인 후 결과를 시각화합니다.
            """
            reference_image = cv2.imread(reference_image_path, cv2.IMREAD_COLOR)
            if reference_image is None:
                raise ValueError("참조 이미지를 로드할 수 없습니다. 경로를 확인하세요.")
            
            # # 전체 영역에서 이상 여부 판단하기
            # reference_height, reference_width = reference_image.shape[:2]
            # corner_points = [
            #     (0, 0), 
            #     (reference_width, 0), 
            #     (reference_width, reference_height), 
            #     (0, reference_height)
            # ]
            # contour_array = np.array(corner_points, dtype=np.int32)
            # print(contour_array)

            # 마스크 영역에서 이상 여부 판단하기
            image_path = "./data/beat_mask/mask.jpg"
            mask = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            largest_contour = max(contours, key=cv2.contourArea)
            corner_points = largest_contour.reshape(-1, 2)
            contour_array = np.array(corner_points, dtype=np.int32)
            # 이상 영역 탐지 마스킹 영역을 다각형으로 그리기
            # cv2.drawContours(reference_image, [largest_contour], -1, (0, 0, 255), thickness=3)

            is_any_point_inside = False
            for point in test_points:
                point_int = (int(point["coord"][0]), int(point["coord"][1]))
                confidence = point["confidence"]

                result = cv2.pointPolygonTest(contour_array, point_int, False)
                if result >= 0:
                    if confidence > threshold: #확실한 이상일 때에만 실행
                        print(f'이상 영역 중심 좌표: {point_int} | 평균 confidence: {confidence:.4f}')
                        logger.info(f"[Detect] Point: {point_int} | Confidence: {confidence:.4f}")
                        is_any_point_inside = True

            # 모든 이상 영역 중심 좌표를 그리기
            visualize_and_save(reference_image, corner_points, test_points, is_any_point_inside, output_dir, output_filename)
            return is_any_point_inside

        def process_anomaly(self, anomaly_map, latest_images):
            """
            anomaly_map을 기반으로 이상 영역 탐지 및 연결 영역(Connected Components) 분석 후
            원본 이미지에 박스와 중심점을 표시하고 부스 내부에 이상이 있는지 판단합니다.
            """
            binary_mask = (np.mean(anomaly_map, axis=0) > threshold).astype(np.float32)
            indices = np.argwhere(binary_mask > 0)
            
            if len(indices) == 0:
                print("=> 0: 부스 내부가 깨끗합니다.")
                return 0
            else:
                labeled_array, num_features = label(binary_mask)
                objects = find_objects(labeled_array)
                
                # 원본 이미지 로드 (원본 크기 유지)
                original_image = Image.open(latest_images[0])
                original_width, original_height = original_image.size
                draw = ImageDraw.Draw(original_image)

                # 256x256 기준 anomaly_map을 원본 좌표계로 변환
                scale_x = original_width / 256
                scale_y = original_height / 256

                box_centers = []
                for obj_slice in objects:
                    y_min, y_max = obj_slice[0].start, obj_slice[0].stop
                    x_min, x_max = obj_slice[1].start, obj_slice[1].stop

                    # confidence 계산 (256x256 기준)
                    anomaly_region = anomaly_map[0][y_min:y_max, x_min:x_max]
                    region_confidence = round(np.mean(anomaly_region), 4)
                    
                    # print(f"이상 객체 평균 confidence: {region_confidence:.4f}")

                    # 원본 이미지 좌표로 변환
                    x_min = int(x_min * scale_x)
                    x_max = int(x_max * scale_x)
                    y_min = int(y_min * scale_y)
                    y_max = int(y_max * scale_y)

                    x_center = (x_min + x_max) // 2
                    y_center = (y_min + y_max) // 2

                    box_centers.append({
                        "coord": (x_center, y_center),
                        "confidence": region_confidence
                    })

                    # 박스 및 점 그리기
                    box_coords = (x_min, y_min, x_max, y_max)
                    draw.rectangle(box_coords, outline="red", width=3)
                    draw.ellipse(
                        (x_center - 5, y_center - 5, x_center + 5, y_center + 5),
                        fill="blue",
                        outline="blue"
                    )
                
                # 박스가 그려진 결과 이미지를 저장
                output_dir = ["output_img_anomaly", "output_img_normal"]
                for directory in output_dir:
                    os.makedirs(directory, exist_ok=True)
                # output_filename = f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_{os.path.splitext(os.path.basename(latest_images[0]))[0]}_boxed_points.png"
                output_filename = f"{os.path.splitext(os.path.basename(latest_images[0]))[0]}_boxed_points.png"
                is_any_point_inside = check_points_in_polygon(box_centers, latest_images[0], output_dir, output_filename)
                
                if is_any_point_inside:
                    print("=> 1: 이물질이 감지되었습니다.")
                    return 1
                else:
                    print("=> 0: 부스 내부가 깨끗합니다.")
                    return 0

        def run_inference(self, preprocessed_image, latest_images):
            """
            전처리된 이미지와 기타 데이터를 이용하여 추론을 수행하고,
            추론 시간 기록, 결과 시각화 및 이상 영역 처리를 진행합니다.
            """
            inference_time = datetime.now()
            feats_t, feats_s = self.forward(preprocessed_image.unsqueeze(0).cpu())
            anomaly_map, _ = self.evaluator.cal_anomaly_map(feats_t, feats_s, [256, 256])
            anomaly_flag = process_anomaly(self, anomaly_map, latest_images)
            
            # 로그 기록 (모델 이름과 체크포인트 포함, 인퍼런스 결과 기록)
            logger.info(f"[Inference Info] Booth: {booth_id} | Time: {inference_time} | Model: {self.model_name} | Checkpoint: {self.checkpoint_path} | Inference result: {anomaly_flag}")
            
            # MQTT 메시지 발행 (결과 기록 포함)
            mqtt_publish(booth_id, topic, mqtt_host, port, anomaly_flag)


        """
        전체 테스트 프로세스를 실행합니다.
        1. 임시 디렉토리 설정 및 리셋
        2. 최신 이미지 불러오기 및 전처리
        3. 추론 실행 및 결과 처리
        """
        setup_temp_dir(self)

        folder_path = 'data/beat'
        threshold = 0.059 #천안 버전

        num_files = 1
        latest_images = get_latest_images(folder_path, num_files=num_files)
        if not latest_images:
            return None
        
        results = []
        for image_path in latest_images:
            print("#################################################################################################")
            print(f'추론 대상: {image_path}')
            logger.info(f"")
            logger.info(f"[Target] Image_path: {image_path}")
            preprocessed_image = preprocess_image(image_path)
            result = run_inference(self, preprocessed_image, [image_path])
            results.append(result)
        return results
