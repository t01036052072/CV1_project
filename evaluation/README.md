# Model Evaluation

## 1. 평가 목적

ResNet, ViT, Frequency-based CNN의 분류 성능 및 상호 보완성을 분석하고, 동적 모델 선택 라우터의 개발 타당성을 검증한다.

## 2. 공통 예측 CSV 규격

| Column | Description |
|---|---|
| image_id | 이미지 고유 ID |
| true_label | 실제 정답 (Real=0, Fake=1) |
| pred_label | 모델 예측 결과 |
| prob_real | Real 예측 확률 |
| prob_fake | Fake 예측 확률 |
| inference_ms | 이미지당 추론 시간(ms) |

모든 모델은 동일한 검증 데이터와 이미지 ID를 사용해야 한다.

예측 확률은 Softmax 적용 이후의 값을 저장하며, 이미지별 추론 시간은 가능한 한 동일한 하드웨어 및 측정 조건에서 기록한다.

Validation F1-score가 가장 높았던 체크포인트를 기준으로 예측 결과를 생성한다.

## 3. 평가 항목

- Accuracy
- Precision
- Recall
- F1-score
- AUROC
- Oracle Accuracy
- 모델별 고유 정답 비율
- 전체 모델 공통 오답 비율
- 동일 가중치 앙상블 성능
- 추론 시간

## 4. 실행 방법

필요 라이브러리 설치:

`pip install pandas numpy scikit-learn`

프로젝트 최상위 폴더에서 실행:

`python evaluation/evaluate.py`

## 5. 주의사항

sample_predictions 폴더의 CSV 파일은 평가 코드 검증을 위해 생성한 가상 데이터이며 실제 모델의 학습 및 평가 결과가 아니다.

라우터 설계에 사용한 데이터와 최종 성능 평가용 테스트 데이터는 분리한다.