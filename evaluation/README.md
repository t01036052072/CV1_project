# Model Evaluation

## 1. 평가 목적

ResNet, ViT, Frequency-based CNN의 분류 성능 및 상호 보완성을 분석하고, 동적 모델 선택 라우터의 개발 타당성을 검증한다.

## 2. 공통 학습 규격

- 동일한 Train 및 Validation 데이터 사용
- 학습·검증·최종 테스트 데이터 분리
- 입력 이미지 크기: 224×224
- 클래스 레이블: Real=0, Fake=1
- Random Seed: 42
- Loss Function: CrossEntropyLoss
- 데이터 증강: 1차 실험에서는 미적용
- 최적 모델 저장 기준: Validation F1-score 최고

Batch Size, Optimizer, Learning Rate, Epoch 및 모델별 전용 전처리는 모델 특성에 따라 다르게 설정할 수 있으며, 사용한 설정값을 기록한다.

## 3. 공통 예측 CSV 규격

| Column | Description | Required |
|---|---|---|
| image_id | 이미지 고유 ID | O |
| true_label | 실제 정답 | O |
| pred_label | 모델 예측 결과 | O |
| prob_real | Real 예측 확률 | O |
| prob_fake | Fake 예측 확률 | O |
| inference_ms | 이미지당 추론 시간(ms) | X |

### 이미지 ID 생성 규칙

- 공통 manifest의 고유 ID를 우선 사용한다.
- manifest ID를 사용하지 않는 경우 평가 폴더 기준 상대 경로를 사용한다.
- 모든 모델에서 동일한 ID 생성 방식을 사용한다.
- 경로 구분자는 `/`로 통일한다.
- 이미지 탐색 순서에 따른 순차 번호는 사용하지 않는다.

### 예측 결과 저장 규칙

- 예측 확률은 Softmax 적용 이후의 값을 저장한다.
- prob_real과 prob_fake의 합은 1이어야 한다.
- 모든 모델은 동일한 평가 이미지와 정답 레이블을 사용한다.
- 추론 시간은 동일한 하드웨어 및 실행 환경에서 별도로 측정한다.

## 4. 공통 평가 지표

- Accuracy
- Precision
- Recall
- F1-score
- AUROC
- Oracle Accuracy
- 모델별 고유 정답 비율
- 전체 모델 공통 오답 비율
- 동일 가중치 앙상블 성능
- 확신도 구간별 정확도
- 모델 간 예측 불일치율
- 추론 시간

Precision, Recall, F1-score는 Fake=1을 양성 클래스로 설정한다.

## 5. 이미지 변형 실험

- Original: 원본 이미지
- JPEG50: JPEG 품질 50 압축
- Resize112: 112×112 축소 후 224×224 복원

모든 모델에 동일한 RGB 이미지 변형을 적용한 후 모델별 전용 전처리를 수행한다.

보간 방식 등 세부 변형 조건은 실험 전에 통일하며, 각 조건의 이미지별 예측 결과를 별도 CSV로 저장한다.

## 6. 실행 방법

필요 라이브러리 설치:

`pip install pandas numpy scikit-learn`

프로젝트 최상위 폴더에서 실행:

`python evaluation/evaluate.py`

## 7. 주의사항

- sample_predictions의 CSV는 평가 코드 검증용 가상 데이터이다.
- 실제 예측 결과와 가상 데이터를 구분하여 관리한다.
- 최종 테스트 데이터는 모델 선택, 라우터 설계, 학습 및 임계값 결정에 사용하지 않는다.