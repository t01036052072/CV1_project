# CV1_project
CV Model Router
1. 프로젝트 소개
본 프로젝트는 AI 생성 이미지와 실제 이미지를 분류하는 컴퓨터비전 모델 선택 라우터를 개발하는 것을 목표로 한다.

ResNet과 Vision Transformer(ViT)의 성능과 오류 패턴을 비교하고, 입력 이미지에 따라 적절한 모델을 선택적으로 활용하여 탐지 성능 또는 추론 효율을 개선하고자 한다.

2. 프로젝트 목표
- AI 생성 이미지와 실제 이미지를 구분하는 이진 분류 모델 개발
- ResNet과 ViT의 성능 및 추론 효율 비교
- 두 모델의 예측 오류 및 상호 보완성 분석
- 선택적 모델 실행을 위한 라우터 개발
- 학습에 사용하지 않은 생성기에 대한 일반화 성능 평가

3. 데이터셋
Genlmage
- 학습 생성기 : Stable Diffusion V1.4, BigGAN
- 미지 생성기 테스트 : GLIDE, Wukong
- 초기 데이터 규모 : 12000장(계획)
- 입력 이미지 크기 : 224 x 224
- 분류 클래스 : Real(0), Fake(1)

데이터셋: https://github.com/GenImage-Dataset/GenImage

4. 모델 구성
- ResNet : CNN 기반 이미지 분류 모델
- ViT : Transformer 기반 이미지 분류 모델
- Router : 입력 이미지 및 모델 예측 정보를 이용하여 모델 실행 또는 선택을 결정하는 모듈

초기 라우터는 ResNet의 예측 신뢰도를 기반으로 ViT의 추가 실행 여부를 결정하는 방식을 후보로 검토한다.

5. 평가 지표
- Accuracy
- Precision
- Recall
- F1-score
- AUROC
- 추론 시간
- Joint Error Rate
- Disagreement Rate
- Oracle Accuracy 및 Oracle Gain

6. 실험 계획 문서
- 실험 계획
- 데이터 분할 및 누출 방지 기준

7. 진행 규칙
- 기능별 브랜치를 생성하여 개발한다.
- 브랜치 이름은 feature/기능명, docs/문서명, fix/수정명 형식을 사용한다.
- 작업 완료 후 Pull Request(PR)를 통해 main에 병합한다.
- 공통 파일 수정 시 팀원에게 사전 공유한다.
- Python 파일과 함수 이름은 영어 snake_case로 작성한다. 
- 모델 학습과 평가에는 공통 데이터 분할 파일을 사용한다.
- 원본 이미지 및 대용량 모델 가중치는 GitHub에 직접 업로드하지 않는다.
- 코드 수정 시 변경 내용과 실험 결과를 기록한다.

8. 프로젝트 진행 단걔
1) 실험 계획 및 데이터 분할 기준 수립
2) 데이터 확보 및 전처리
3) ResNet과 ViT 베이스라인 구축
4) 모델별 성능 및 상호 보완성 분석
5) Go/No-Go 판단
6) 라우터 설계 및 구현
7) Known/Unknown Test 평가
8) 실험 결과 정리 및 프로젝트 완성