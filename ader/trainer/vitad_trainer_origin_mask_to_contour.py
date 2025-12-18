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
import subprocess
import matplotlib.cm as cm
import matplotlib.pyplot as plt
from util.vis import vis_rgb_gt_amp
# 로깅 설정
log_file = "inference.log"
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s', filename=log_file, filemode='a')
logger = logging.getLogger(__name__)

# XML 설정 로드
tree = ET.parse('/home/sdt/workspace/mlmv/anomaly/coffee_booth_anomaly/conf.xml')
root = tree.getroot()
booth_id = root.find('booth_id').text
mqtt_host = root.find('mqtt_url').text
port = int(root.find('port').text)
topic = root.find('topic_output').text

# 메시지 파일 불러오기


# # MQTT 전송 함수 publish = 데이터를 beat측으로 보내는 함수
# def mqtt_publish(booth_id, topic, host, port, anomaly_flag):
#     client = mqtt.Client()
#     client.connect(host, port)
#     client.loop_start()

#     now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
#     with open('/home/sdt/workspace/mlmv/anomaly/coffee_booth_anomaly/received_message.json', 'r') as f:
#         received_message = json.load(f)
        
#     # 기본 응답 메시지
#     message = {
#         "uuid": received_message.get("uuid", ""),
#         "booth_id": booth_id,
#         "type": received_message.get("type", "booth_check"),
#         "value": str(anomaly_flag),
#         "datetime": now
#     }

#     try:
#         # MQTT 메시지 전송 전에 성공 여부 설정
#         message["result_code"] = "2000"
#         message["description"] = "부스 이물감지를 성공하였습니다."
#         messageJson = json.dumps(message, ensure_ascii=False)

#         result = client.publish(topic, messageJson, 1)
#         success = result.rc == mqtt.MQTT_ERR_SUCCESS

#         if not success:
#             message["result_code"] = "3000"
#             message["description"] = "부스 이물감지를 실패하였습니다."
#             messageJson = json.dumps(message, ensure_ascii=False)

#         logger.info(f"[MQTT Publish] Booth: {booth_id} | Topic: {topic} | Message: {messageJson} | Success: {success}")

#     except Exception as e:
#         message["result_code"] = "3000"
#         message["description"] = "부스 이물감지를 실패하였습니다."
#         messageJson = json.dumps(message, ensure_ascii=False)
#         logger.error(f"[MQTT Error] {str(e)}")

#     finally:
#         client.loop_stop()
#         client.disconnect()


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
        print(f"cfg_path_left: {self.cfg.cfg_path_left}")
        print(f"cfg_path_right: {self.cfg.cfg_path_right}")
        print(f"cfg_path_center: {self.cfg.cfg_path_center}")

        def setup_temp_dir(self):
            """임시 디렉토리 초기화 및 리셋"""
            if self.master:
                if os.path.exists(self.tmp_dir):
                    shutil.rmtree(self.tmp_dir)
                os.makedirs(self.tmp_dir, exist_ok=True)
            self.reset(isTrain=False)

        def run_ptz_capture(cam_num):
            try:
                subprocess.run(
                    ['python', '/home/sdt/workspace/mlmv/anomaly/coffee_booth_anomaly/ptz_capture_cam12.py', '--cam_num', cam_num],
                    check=True
                )
                print("스크립트 실행 완료")
            except subprocess.CalledProcessError as e:
                print(f"스크립트 실행 중 오류 발생: {e}")

        def get_latest_images(folder_path, extensions=('png', 'jpg', 'jpeg', 'JPG'), num_files=1):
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

            # return sorted_files
            return sorted_files[:num_files]

        def preprocess_image(image_path):
            transform = transforms.Compose([
                transforms.Resize((512, 512)), # 256, 256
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
                    x, y = int(point["coord"][0]), int(point["coord"][1])
                    # print(f"length of corner_points: {len(corner_points)}")
                    if self.cfg.cfg_path_right:
                        in_outer = cv2.pointPolygonTest(np.array(corner_points[0], np.int32), (x, y), False) >= 0 ##corner_points[0] = 외곽 컨투어

                        in_any_hole = False
                        for mask_idx in range(len(corner_points)):
                        # color = (0, 0, 255) if result >= 0 else (0, 255, 0)  # 빨강 or 초록
                            if mask_idx == 0:
                                continue  # 외곽 컨투어는 이미 확인했으므로 건너뜀
                            elif cv2.pointPolygonTest(np.array(corner_points[mask_idx], np.int32), (x, y), False) >= 0: ##0보다 크거나 같으면, True로 나올거고, 그 말은 구멍안에 있다는 뜻이다.
                                in_any_hole = True
                                break
                                ## out_hole이 true면, 구멍안에 있지 않다. (밖에 있다), false면 구멍 안에 있다.
                        # print(f'인아우터 {in_outer}')
                        # print(f'아웃홀 {out_hole}')
                        # color = (0, 0, 255) if out_hole >= 0 else (0, 255, 0)  # 빨강 or 초록
                        if in_outer and not in_any_hole: ## 이물질이 외곽 안에 있고 구멍 밖에 있을 때
                            color = (0, 0, 255) 
                        else:
                            color = (0, 255, 0)  ## 이물질이 외곽 밖에 있거나 구멍 안에 있을 때


                    elif self.cfg.cfg_path_center:
                        for contour in corner_points:
                            in_mask = cv2.pointPolygonTest(np.array(contour, np.int32), (x, y), False) >= 0 ##안에 있어야 우리가 원하는 이상 영역
                        if in_mask:
                            color = (0, 0, 255) 
                        else:
                            color = (0, 255, 0)  # 빨강 or 초록

                            
                    elif self.cfg.cfg_path_left:
                        in_outer = cv2.pointPolygonTest(np.array(corner_points[0], np.int32), (x, y), False) >= 0
                        # color = (0, 0, 255) if result >= 0 else (0, 255, 0)  # 빨강 or 초록
                        out_hole = cv2.pointPolygonTest(np.array(corner_points[1], np.int32), (x, y), False) < 0 ## 0보다 작으면 (-1이면) 바깥에 있다는 뜻
                        # color = (0, 0, 255) if out_hole >= 0 else (0, 255, 0)  # 빨강 or 초록
                        if in_outer and out_hole:
                            color = (0, 0, 255) 
                        else:
                            color = (0, 255, 0)  # 빨강 or 초록

                    # 🔵 중심점
                    cv2.circle(reference_image, (x, y), 10, color, -1)

                    # 🟥 박스
                    if "bbox" in point:
                        x_min, y_min, x_max, y_max = point["bbox"]
                        cv2.rectangle(reference_image, (x_min, y_min), (x_max, y_max), color, 2)

                        # confidence 텍스트 (선택)
                        cv2.putText(reference_image, f"{point['confidence']:.3f}",
                                    (x_min, y_min - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                        
                if self.cfg.cfg_path_left:
                    anomaly_output_path = os.path.join(f"/home/sdt/workspace/mlmv/anomaly/coffee_booth_anomaly/data/inf_result/beat_left/{output_dir[0]}", output_filename)
                    cv2.imwrite(anomaly_output_path, reference_image)
                    print(f"이상 영역 시각화: {anomaly_output_path}")
                elif self.cfg.cfg_path_right:
                    anomaly_output_path = os.path.join(f"/home/sdt/workspace/mlmv/anomaly/coffee_booth_anomaly/data/inf_result/beat_right/{output_dir[0]}", output_filename)
                    cv2.imwrite(anomaly_output_path, reference_image)
                    print(f"이상 영역 시각화: {anomaly_output_path}")
                elif self.cfg.cfg_path_center:
                    # 이상이 있는 경우, 기존 output_img_anomaly 폴더에 저장
                    anomaly_output_path = os.path.join(f"/home/sdt/workspace/mlmv/anomaly/coffee_booth_anomaly/data/inf_result/beat_center/{output_dir[0]}", output_filename)
                    cv2.imwrite(anomaly_output_path, reference_image)
                    print(f"이상 영역 시각화: {anomaly_output_path}")

            else:
                if self.cfg.cfg_path_left:
                    normal_output_path = os.path.join(f"/home/sdt/workspace/mlmv/anomaly/coffee_booth_anomaly/data/inf_result/beat_left/{output_dir[1]}", output_filename)
                    cv2.imwrite(normal_output_path, reference_image)
                    print(f"정상 이미지 저장: {normal_output_path}")
                elif self.cfg.cfg_path_right:
                    normal_output_path = os.path.join(f"/home/sdt/workspace/mlmv/anomaly/coffee_booth_anomaly/data/inf_result/beat_right/{output_dir[1]}", output_filename)
                    cv2.imwrite(normal_output_path, reference_image)
                    print(f"정상 이미지 저장: {normal_output_path}")                    
                elif self.cfg.cfg_path_center:
                    # 이상 영역이 없으면 점을 찍지 않은 원본 이미지를 output_img_normal 폴더에 저장
                    # normal_output_path = os.path.join(output_dir[1], output_filename)
                    normal_output_path = os.path.join(f"/home/sdt/workspace/mlmv/anomaly/coffee_booth_anomaly/data/inf_result/beat_center/{output_dir[1]}", output_filename)
                    cv2.imwrite(normal_output_path, reference_image)
                    print(f"정상 이미지 저장: {normal_output_path}")





        def check_points_in_polygon_left(test_points, reference_image_path, output_dir="output", output_filename="annotated_image.png"):
            """
            참조 이미지의 네 모서리를 기준으로 다각형을 구성하고,
            테스트 포인트 중 하나라도 내부에 있는지 확인 후 결과를 시각화합니다.
            """
            reference_image = cv2.imread(reference_image_path, cv2.IMREAD_COLOR)
            if reference_image is None:
                raise ValueError("참조 이미지를 로드할 수 없습니다. 경로를 확인하세요.")
            
            # Load the mask image (binary: 0 or 255)
            mask = cv2.imread("/home/sdt/workspace/mlmv/anomaly/coffee_booth_anomaly/data/beat_mask/mask_left.jpg", cv2.IMREAD_GRAYSCALE)
            #mask = cv2.imread("./data/beat_mask/mask_left.jpg", cv2.IMREAD_GRAYSCALE)

            # Threshold to ensure binary image
            _, thresh = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

            # Find contours with hierarchy
            contours, hierarchy = cv2.findContours(thresh, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

            # hierarchy: [ [next, prev, child, parent], ... ]
            hierarchy = hierarchy[0]  # shape: (n, 4)

            # Find the largest outer contour
            outer_contours = []
            inner_contours = []

            for i, h in enumerate(hierarchy):
                parent = h[3]
                area = cv2.contourArea(contours[i])
                if area < 100:  # 작은 노이즈 제거 (픽셀 수 기준 조절 가능)
                    continue

                if parent == -1:
                    outer_contours.append((i, area))  # 외곽
                else:
                    inner_contours.append((i, area))  # 구멍 (자식 contour)

            # 면적 기준으로 외곽 contour 1개, 구멍 1개 선택
            outer_index = max(outer_contours, key=lambda x: x[1])[0]
            inner_index = max(inner_contours, key=lambda x: x[1])[0]

            outer_contour = contours[outer_index]
            # print(f"outer_contour: {outer_contour}")
            inner_contour = contours[inner_index]
            # print(f"inner_contour: {inner_contour}")


            # 그리기 (외곽은 파랑, 구멍은 빨강)
            cv2.drawContours(reference_image, contours, outer_index, (255, 0, 0), thickness=3)
            cv2.drawContours(reference_image, contours, inner_index, (255, 0, 0), thickness=3) 
            # plt.imshow(cv2.cvtColor(reference_image, cv2.COLOR_BGR2RGB))
            corner_points = [outer_contour, inner_contour]

            is_any_point_inside = False
            for point in test_points:
                point_int = (int(point["coord"][0]), int(point["coord"][1]))
                confidence = point["confidence"]
                ## 결과 판단 (외곽 사각형 안 & 구멍 안에 있는지 확인)
                in_outer = cv2.pointPolygonTest(outer_contour, point_int, False) >= 0
                out_hole = cv2.pointPolygonTest(inner_contour, point_int, False) < 0
                # result = cv2.pointPolygonTest(contour_array, point_int, False)
                if in_outer and out_hole:
                # if result >= 0:
                    if confidence > threshold: #확실한 이상일 때에만 실행
                        print(f'이상 영역 중심 좌표: {point_int} | 평균 confidence: {confidence:.4f}')
                        logger.info(f"[Detect] Point: {point_int} | Confidence: {confidence:.4f}")
                        is_any_point_inside = True
            #is_any_point_inside = True # 이 코드는 마스크 안에 detect 된 결과가 있으면서 threshold를 넘지 않아서 normal로 판정된 결과도 visualize 이미지를 보기위함

            visualize_and_save(reference_image, corner_points, test_points, is_any_point_inside, output_dir, output_filename)
            return is_any_point_inside


        def check_points_in_polygon_right(test_points, reference_image_path, output_dir="output", output_filename="annotated_image.png"):
            """
            참조 이미지의 네 모서리를 기준으로 다각형을 구성하고,
            테스트 포인트 중 하나라도 내부에 있는지 확인 후 결과를 시각화합니다.
            """
            reference_image = cv2.imread(reference_image_path, cv2.IMREAD_COLOR)
            # reference_image = cv2.imread("/home/sdt/workspace/mlmv/anomaly/cenan_right/data/beat/20250925-132728-924_cam2-3020-655-10.jpg", cv2.IMREAD_COLOR)
            
            if reference_image is None:
                raise ValueError("참조 이미지를 로드할 수 없습니다. 경로를 확인하세요.")

            # Load the mask image (binary: 0 or 255)
            mask = cv2.imread("/home/sdt/workspace/mlmv/anomaly/coffee_booth_anomaly/data/beat_mask/mask_right.jpg", cv2.IMREAD_GRAYSCALE)

            #mask = cv2.imread("./data/beat_mask/mask_right.jpg", cv2.IMREAD_GRAYSCALE)
            # plt.imshow(mask)

            # Threshold to ensure binary image
            _, thresh = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
            

            # Find contours with hierarchy
            contours, hierarchy = cv2.findContours(thresh, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)

            # hierarchy: [ [next, prev, child, parent], ... ]
            hierarchy = hierarchy[0]  # shape: (n, 4)

            # Find the largest outer contour
            outer_contours = []
            inner_contours = []

            for i, h in enumerate(hierarchy):
                parent = h[3]
                area = cv2.contourArea(contours[i])
                if area < 100:  # 작은 노이즈 제거 (픽셀 수 기준 조절 가능)
                    continue

                if parent == -1:
                    outer_contours.append((i, area))  # 외곽
                else:
                    inner_contours.append((i, area))  # 구멍 (자식 contour)

            # 면적 기준으로 외곽 contour 1개, 구멍 1개 선택
            outer_index = max(outer_contours, key=lambda x: x[1])[0]
            # inner_index = max(inner_contours, key=lambda x: x[1])[0]

            outer_contour = contours[outer_index]
            
            # print(f"outer_contour: {outer_contour}")
            inner_contour_0 = contours[1]
            #inner_contour_1 = contours[2]
            #inner_contour_2 = contours[3]

            # 그리기 (외곽은 파랑, 구멍은 빨강)
            cv2.drawContours(reference_image, contours, outer_index, (255, 0, 0), thickness=3)
            cv2.drawContours(reference_image, contours, 1, (255, 0, 0), thickness=3) 
            #cv2.drawContours(reference_image, contours, 2, (255, 0, 0), thickness=3)
            #cv2.drawContours(reference_image, contours, 3, (255, 0, 0), thickness=3)
            # plt.imshow(cv2.cvtColor(reference_image, cv2.COLOR_BGR2RGB))
            corner_points = [outer_contour, inner_contour_0]

            is_any_point_inside = False
            for point in test_points:
                point_int = (int(point["coord"][0]), int(point["coord"][1]))

                ##checking inference points
                # reference_image = cv2.circle(img=reference_image, center=(int(point["coord"][0]), int(point["coord"][1])), radius=3, color=(0, 255, 0), thickness=-1)

                # with open('/home/sdt/workspace/mlmv/anomaly/point_inf.pkl', 'wb') as file:
                #     # pickle.dump(저장할 객체, 파일 객체)
                #     pickle.dump(point, file)

                confidence = point["confidence"]
                ## 결과 판단 (외곽 사각형 안 & 구멍 안에 있는지 확인)
                ## in_outer: 외곽 컨투어 안에 있는지 (0 이상이면 안에 있음 True)
                in_outer = cv2.pointPolygonTest(outer_contour, point_int, False) >= 0
                # print(outer_contour)
                # print(point_int)
                ## in_outer가 True 면 외곽컨투어 안에 있다는 뜻
                # out_hole = cv2.pointPolygonTest(inner_contour, point_int, False) < 0

                ##https://chatgpt.com/c/68c7a18e-1e20-832e-b218-2345e0d6b9bf
                out_hole = True  ##out_hole 가 True 면 구멍 밖에 있다는 뜻
                for ic in [inner_contour_0]:
                    if cv2.pointPolygonTest(ic, point_int, False) >= 0:
                        # print('point가 구멍 안에 있음')
                        # reference_image = cv2.circle(img=reference_image, center=(int(point["coord"][0]), int(point["coord"][1])), radius=3, color=(0, 255, 0), thickness=-1)
                        out_hole = False  # 구멍 안에 들어갔으면 False
                    else:
                        out_hole = True
                
                # print(f"in_outer: {in_outer}")
                # print(f"out_hole: {out_hole}")
                # print("==========================")                
                    
                # result = cv2.pointPolygonTest(contour_array, point_int, False)
                if in_outer==True and out_hole==True: ## 이물질이 외곽 안에 있고 구멍 밖에 있을 때
                    # reference_image = cv2.circle(img=reference_image, center=(int(point["coord"][0]), int(point["coord"][1])), radius=3, color=(0, 255, 0), thickness=-1)
                    # cv2.imwrite('/home/sdt/workspace/mlmv/anomaly/point_inf.png', reference_image)
                # if result >= 0:
                    if confidence > threshold: #확실한 이상일 때에만 실행
                        print(f'이상 영역 중심 좌표: {point_int} | 평균 confidence: {confidence:.4f}')
                        logger.info(f"[Detect] Point: {point_int} | Confidence: {confidence:.4f}")
                        is_any_point_inside = True

            # cv2.imwrite('/home/sdt/workspace/mlmv/anomaly/point_inzzf.png', reference_image)            

            # 모든 이상 영역 중심 좌표를 그리기
            visualize_and_save(reference_image, corner_points, test_points, is_any_point_inside, output_dir, output_filename)
            return is_any_point_inside




        def check_points_in_polygon_center(test_points, reference_image_path, output_dir="output", output_filename="annotated_image.png"):
            """
            참조 이미지의 네 모서리를 기준으로 다각형을 구성하고,
            테스트 포인트 중 하나라도 내부에 있는지 확인 후 결과를 시각화합니다.
            """
            reference_image = cv2.imread(reference_image_path, cv2.IMREAD_COLOR)
            # reference_image = cv2.imread("/home/sdt/workspace/mlmv/anomaly/coffee_booth_anomaly/data/beat_center/ptz_image.jpg", cv2.IMREAD_COLOR)
            # plt.imshow(reference_image)
            # if reference_image is None:
            #     raise ValueError("참조 이미지를 로드할 수 없습니다. 경로를 확인하세요.")
            
            # # # # 전체 영역에서 이상 여부 판단하기
            # # reference_height, reference_width = reference_image.shape[:2]
            # # corner_points = [
            # #     (0, 0), 
            # #     (reference_width, 0), 
            # #     (reference_width, reference_height), 
            # #     (0, reference_height)
            # # ]
            # # contour_array = np.array(corner_points, dtype=np.int32)
            # # print(contour_array)


            # # # 마스크 영역에서 이상 여부 판단하기
            image_path = "/home/sdt/workspace/mlmv/anomaly/coffee_booth_anomaly/data/beat_mask/mask_center.jpg"
            mask = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            # plt.imshow(mask)
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            sorted_contours = sorted(contours, key=cv2.contourArea, reverse=True)
            largest_two_contours = sorted_contours[:2]
            for contour in largest_two_contours:
                corner_points = contour.reshape(-1, 2)
                contour_array = np.array(corner_points, dtype=np.int32)
                cv2.drawContours(reference_image, [contour], -1, (255, 0, 0), thickness=3)
            # plt.imshow(reference_image)



            is_any_point_inside = False
            for point in test_points:
                point_int = (int(point["coord"][0]), int(point["coord"][1]))

                ##checking inference points
                # reference_image = cv2.circle(img=reference_image, center=(int(point["coord"][0]), int(point["coord"][1])), radius=3, color=(0, 255, 0), thickness=-1)

                # with open('/home/sdt/workspace/mlmv/anomaly/point_inf.pkl', 'wb') as file:
                #     # pickle.dump(저장할 객체, 파일 객체)
                #     pickle.dump(point, file)

                confidence = point["confidence"]


                ##https://chatgpt.com/c/68c7a18e-1e20-832e-b218-2345e0d6b9bf
                in_mask = False  ##in_hole 이 True 면 우리가 원하는 구역 안에 있다는 뜻
                for contour in largest_two_contours:
                    if cv2.pointPolygonTest(contour, (point_int), False) >= 0:
                    # if cv2.pointPolygonTest(contour, (200, 600), False) >= 0:
                        
                    #     print('point가 구멍 안에 있음')
                    #     color = (0, 0, 255) 
                    #     cv2.circle(reference_image, (200, 600), 10, color, -1)
                        # reference_image = cv2.circle(img=reference_image, center=(int(point["coord"][0]), int(point["coord"][1])), radius=3, color=(0, 255, 0), thickness=-1)
                        in_mask = True  # 구멍 안에 들어갔으면 False
                    else:
                        in_mask = False

                # plt.imshow(reference_image)

                if in_mask: ## 이물질이 외곽 안에 있고 구멍 밖에 있을 때
                    if confidence > threshold: #확실한 이상일 때에만 실행
                        print(f'이상 영역 중심 좌표: {point_int} | 평균 confidence: {confidence:.4f}')
                        logger.info(f"[Detect] Point: {point_int} | Confidence: {confidence:.4f}")
                        is_any_point_inside = True
                #is_any_point_inside = True # 이 코드는 마스크 안에 detect 된 결과가 있으면서 threshold를 넘지 않아서 normal로 판정된 결과도 visualize 이미지를 보기위함
                
                
            visualize_and_save(reference_image, largest_two_contours, test_points, is_any_point_inside, output_dir, output_filename)
            return is_any_point_inside


        def process_anomaly(self, anomaly_map, latest_images):
            """
            anomaly_map을 기반으로 이상 영역 탐지 및 연결 영역(Connected Components) 분석 후
            원본 이미지에 박스와 중심점을 표시하고 부스 내부에 이상이 있는지 판단합니다.
            """

            binary_mask = (np.mean(anomaly_map, axis=0) > threshold).astype(np.float32)
            print("anomaly_map stats:", np.min(anomaly_map), np.max(anomaly_map), np.mean(anomaly_map))
    
            indices = np.argwhere(binary_mask > 0)
            
            
            if len(indices) == 0:
                print("=> 0: 부스 내부가 깨끗합니다.")
                print("=> 0: 아무런 이상물질이 이미지 전체 중 찍히지 않았습니다.")
                # output_dir = 'output_img_normal'
                # output_filename = f"{os.path.splitext(os.path.basename(latest_images[0]))[0]}_boxed_points.png"
                # normal_output_path = os.path.join(output_dir, output_filename)
                # cv2.imwrite(normal_output_path, latest_images[0])
                return 0
            else:
                labeled_array, num_features = label(binary_mask)
                objects = find_objects(labeled_array)
                
                # 원본 이미지 로드 (원본 크기 유지)
                original_image = Image.open(latest_images[0])
                original_width, original_height = original_image.size
                draw = ImageDraw.Draw(original_image)

                # 256x256 기준 anomaly_map을 원본 좌표계로 변환
                scale_x = original_width / 512 # 256
                scale_y = original_height / 512 # 256

                ###### test #####
                binary_mask_ori_size = cv2.resize(binary_mask, (original_width, original_height))
                
                anomlay_map_mask = np.zeros_like(original_image, dtype=np.uint8)
                # 부울 마스크 생성 (0/255 가정; 0/1이면 >0로 동일)
                mask_bool = binary_mask_ori_size > 0
                # 한 번만 인덱싱 할당 (브로드캐스팅으로 3채널 모두 흰색)
                anomlay_map_mask[mask_bool] = (255, 255, 255)
                cv2.imwrite(f"/home/sdt/workspace/mlmv/anomaly/coffee_booth_anomaly/data/temp/binary_mask_ori_size_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S_%f')[:-3]}.jpg", anomlay_map_mask)
                
                # 색상 지정 (예: 빨간색)
                color = (0, 0, 255)  # BGR 순서 (파,초,빨)
                # 마스크를 색상 채널 3개로 확장
                colored_mask = np.zeros_like(original_image)
                colored_mask[binary_mask_ori_size > 0] = color
                # 투명도 설정
                alpha = 0.4  # 0=완전투명, 1=불투명
                # 오버레이 합성
                img_np = np.array(original_image)
                #print('====original_image===', img_np.shape)
                #print('====colored_mask====', colored_mask.shape)
                overlayed = cv2.addWeighted(img_np, 1, colored_mask, alpha, 0)
                cv2.imwrite(f"/home/sdt/workspace/mlmv/anomaly/coffee_booth_anomaly/output/binary_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S_%f')[:-3]}.jpg", overlayed.astype(np.uint8))
                ################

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
                        "confidence": region_confidence,
                        "bbox": (x_min, y_min, x_max, y_max)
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
                output_dir = ["anomaly", "normal"]
                for directory in output_dir:
                    os.makedirs(directory, exist_ok=True)
                output_filename = f"{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}_{os.path.splitext(os.path.basename(latest_images[0]))[0]}_boxed_points.png"
                # output_filename = f"{os.path.splitext(os.path.basename(latest_images[0]))[0]}_boxed_points.png"


                # 모든 이상 영역 중심 좌표를 그리기
                if self.cfg.cfg_path_left is not None:
                    is_any_point_inside = check_points_in_polygon_left(box_centers, latest_images[0], output_dir, output_filename)

                elif self.cfg.cfg_path_right is not None:
                    is_any_point_inside = check_points_in_polygon_right(box_centers, latest_images[0], output_dir, output_filename)

                elif self.cfg.cfg_path_center is not None:
                    is_any_point_inside = check_points_in_polygon_center(box_centers, latest_images[0], output_dir, output_filename)


                # is_any_point_inside = check_points_in_polygon(box_centers, latest_images[0], output_dir, output_filename)
                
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
            anomaly_map, _ = self.evaluator.cal_anomaly_map(feats_t, feats_s, [512, 512]) # 256, 256

            ###########################################################################################
            # anomaly_map_ = anomaly_map
            # binary_mask = (np.mean(anomaly_map_, axis=0) > threshold).astype(np.float32)
            # binary_mask = (np.mean(anomaly_map_, axis=0) > threshold).astype(np.uint8)
            # binary_mask = Image.fromarray(binary_mask)
            # binary_mask.save("/home/sdt/workspace/mlmv/anomaly/coffee_booth_anomaly/output/binary_mask.jpg")
            
            # mean = torch.tensor([0.485, 0.456, 0.406], device='cpu')
            # std = torch.tensor([0.229, 0.224, 0.225], device='cpu')
            # img_rec = preprocessed_image.unsqueeze(0).cpu() * std[:, None, None] + mean[:, None, None]
            # print(f"img_rec shape: {img_rec.shape}")
            # # RGB image
            # # img_rec = Image.fromarray((img_rec * 255).type(torch.uint8).cpu().numpy().transpose(1, 2, 0))

            # anomaly_map_ = anomaly_map_ / anomaly_map_.max()
            # anomaly_map_ = cm.jet(anomaly_map_)
            # anomaly_map_ = np.squeeze(anomaly_map_, axis=0)
            # plt.savefig('/home/sdt/workspace/mlmv/anomaly/coffee_booth_anomaly/output/anomaly_map.png')  # PNG 파일로 저장

            # anomaly_map_ = (anomaly_map_[:, :, :3] * 255).astype('uint8')
            # anomaly_map_ = Image.fromarray(anomaly_map_)
            # anomaly_map_.save("/home/sdt/workspace/mlmv/anomaly/coffee_booth_anomaly/output/test.jpg")
            ##################################################################################################
            anomaly_flag = process_anomaly(self, anomaly_map, latest_images)
            
            # 로그 기록 (모델 이름과 체크포인트 포함, 인퍼런스 결과 기록)
            logger.info(f"[Inference Info] Booth: {booth_id} | Time: {inference_time} | Model: {self.model_name} | Checkpoint: {self.checkpoint_path} | Inference result: {anomaly_flag}")
            
            # MQTT 메시지 발행 (결과 기록 포함)
            # mqtt_publish(booth_id, topic, mqtt_host, port, anomaly_flag)
            return anomaly_flag



        """
        전체 테스트 프로세스를 실행합니다.
        1. 임시 디렉토리 설정 및 리셋
        2. 최신 이미지 불러오기 및 전처리
        3. 추론 실행 및 결과 처리
        """
        setup_temp_dir(self)

        folder_path = 'data'
        # threshold = 0.092 #천안 버전:0.059
        # threshold = 0.075 #천안 버전:0.059
        threshold = 0.045 #천안 버전:0.059
        # from glob import glob
        # len(glob(f"{folder_path}/*"))

        if self.cfg.cfg_path_left is not None:
            run_ptz_capture(cam_num='1') #왼쪽 실제 사진 캡쳐
            latest_images = get_latest_images(f"{folder_path}/beat_left", num_files=1)
        elif self.cfg.cfg_path_right is not None:
            run_ptz_capture(cam_num='2') #오른쪽 실제 사진 캡쳐
            latest_images = get_latest_images(f"{folder_path}/beat_right", num_files=1)
        elif self.cfg.cfg_path_center is not None:
            run_ptz_capture(cam_num='3') #센터 실제 사진 캡쳐
            latest_images = get_latest_images(f"{folder_path}/beat_center", num_files=1)
        
        # num_files = 1
        # num_files = len(glob(f"{folder_path}/*"))
        # latest_images = get_latest_images(folder_path, num_files=num_files)
        # if not latest_images:
        #     return None
        # result = 0 # 기본값 설정 (정상)
        # results = []
        for image_path in latest_images:
            print("#################################################################################################")
            print(f"images: {latest_images}")
            print(f'추론 대상: {image_path}')
            logger.info(f"")
            logger.info(f"[Target] Image_path: {image_path}")
            preprocessed_image = preprocess_image(image_path)
            result = run_inference(self, preprocessed_image, [image_path])
            # results.append(result)
            print(f"RESULT: {result}")
        return result
