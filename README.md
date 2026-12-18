# ESOD · 고해상도 드론 영상의 미소 객체 검출

[ESOD 논문](https://arxiv.org/abs/2407.16424)의 구현을 바탕으로 VisDrone에서 검출 모델과 입력 해상도를 바꾸며 평가하는 실험입니다. 모델 구현은 [esod/](esod/), 환경과 벤치마크 실행 스크립트는 저장소 루트에 있습니다.

## 환경부터 확인하기

[기존 환경 보고서](report.md)에는 Python 3.10, CPU용 PyTorch 2.2.1에서 모듈 임포트 테스트 2개를 통과한 기록이 있습니다. GPU 추론 성능은 별도 실험으로 확인해야 합니다.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r esod/requirements.lock
cd esod
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_imports.py -q
```

[테스트 코드](esod/tests/test_imports.py)는 PyTorch, NumPy, 모델 모듈, OpenCV가 새 프로세스에서 로딩되는지 확인합니다. CUDA를 사용하는 경우 [환경 안내](esod/README.md)를 참고해 별도의 GPU 환경을 준비하세요.

## VisDrone 검증 세트 평가

1. [데이터 설정](esod/data/visdrone.yaml)의 `VisDrone/split/val.txt`가 실제 이미지 목록을 가리키는지 확인합니다.
2. 사용할 체크포인트를 준비합니다. 아래 예시는 저장소 루트에 `esod_yolov5m.pt`를 둔 경우입니다.
3. GPU 환경의 `esod/` 디렉터리에서 실행합니다.

```sh
python test.py --weights ../esod_yolov5m.pt --data data/visdrone.yaml --img-size 1536 --batch-size 8 --device 0 --task val --save-txt --project runs/test --name visdrone_esod
```

[전처리](prepare_val_with_sam.sh) · [YOLOv5 비교](compare_yolov5m.sh) · [전체 벤치마크](run_all_benchmarks.sh)

루트 스크립트 일부는 작성 당시의 절대 경로를 사용합니다. 실행 전에 `ROOT`와 가중치 경로를 확인하세요. COCO 가중치와 VisDrone 학습 가중치는 클래스 구성이 달라서 비교표에 훈련 데이터와 입력 크기를 함께 기록해야 합니다.
