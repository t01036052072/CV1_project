import pandas as pd
import numpy as np
from pathlib import Path
from itertools import combinations
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# 예측 결과 파일 경로
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "sample_predictions"

MODEL_FILES = {
    "ResNet": "resnet.csv",
    "ViT": "vit.csv",
    "Frequency": "frequency.csv"
}

# 필수 컬럼
REQUIRED_COLUMNS = [
    "image_id",
    "true_label",
    "pred_label",
    "prob_real",
    "prob_fake",
    "inference_ms"
]


# 1. 모델별 예측 결과 불러오기
def load_predictions():
    predictions = {}

    for model, filename in MODEL_FILES.items():
        df = pd.read_csv(DATA_DIR / filename, dtype={"image_id": str})

        # 필수 컬럼 확인
        if not set(REQUIRED_COLUMNS).issubset(df.columns):
            raise ValueError(f"{model}: 필수 컬럼 누락")

        # 중복 이미지 확인
        if df["image_id"].duplicated().any():
            raise ValueError(f"{model}: 중복 이미지 ID 존재")

        if df.empty or df[REQUIRED_COLUMNS].isna().any().any():
            raise ValueError(f"{model}: 빈 데이터 또는 결측값 존재")

        if not df["true_label"].isin([0, 1]).all():
            raise ValueError(f"{model}: 잘못된 정답 레이블")

        if not df["pred_label"].isin([0, 1]).all():
            raise ValueError(f"{model}: 잘못된 예측 레이블")

        probs = df[["prob_real", "prob_fake"]].to_numpy()

        if not np.isfinite(probs).all():
            raise ValueError(f"{model}: 잘못된 예측 확률")

        if not ((probs >= 0) & (probs <= 1)).all():
            raise ValueError(f"{model}: 확률 범위 오류")

        if not np.allclose(probs.sum(axis=1), 1, atol=0.001):
            raise ValueError(f"{model}: 확률의 합이 1이 아님")

        # 이미지 ID 기준으로 정렬
        df = df.sort_values("image_id").reset_index(drop=True)
        predictions[model] = df

    # 모든 모델이 동일한 이미지로 평가되었는지 확인
    reference = predictions["ResNet"]

    for model, df in predictions.items():
        if not reference["image_id"].equals(df["image_id"]):
            raise ValueError(f"{model}: 이미지 ID 불일치")

        if not reference["true_label"].equals(df["true_label"]):
            raise ValueError(f"{model}: 정답 레이블 불일치")

    return predictions


# 2. 모델별 성능 평가
def evaluate_models(predictions):
    results = []

    for model, df in predictions.items():
        y_true = df["true_label"]
        y_pred = df["pred_label"]
        y_prob = df["prob_fake"]

        results.append({
            "Model": model,
            "Accuracy": accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred, zero_division=0),
            "Recall": recall_score(y_true, y_pred, zero_division=0),
            "F1": f1_score(y_true, y_pred, zero_division=0),
            "AUROC": (
                roc_auc_score(y_true, y_prob)
                if y_true.nunique() == 2 else np.nan
            )
        })

    return pd.DataFrame(results)


# 3. 모델별 정답 여부 계산
def get_correct_predictions(predictions):
    correct = pd.DataFrame()

    for model, df in predictions.items():
        correct[model] = df["true_label"] == df["pred_label"]

    return correct


# 4. 모델 조합별 Oracle Accuracy 계산
def evaluate_oracle(correct):
    results = []

    models = list(correct.columns)

    for size in range(1, len(models) + 1):
        for group in combinations(models, size):

            oracle_accuracy = correct[list(group)].any(axis=1).mean()

            results.append({
                "Models": " + ".join(group),
                "Oracle Accuracy": oracle_accuracy
            })

    return pd.DataFrame(results)


# 5. 모델별 상호 보완성 분석
def evaluate_complementarity(correct):
    results = []

    for model in correct.columns:

        other_models = correct.drop(columns=model)

        # 해당 모델만 정답을 맞힌 경우
        unique_correct = (
            correct[model] & ~other_models.any(axis=1)
        )

        results.append({
            "Model": model,
            "Unique Correct Count": unique_correct.sum(),
            "Unique Correct Rate": unique_correct.mean()
        })

    all_correct = correct.all(axis=1).mean()
    all_wrong = (~correct.any(axis=1)).mean()

    return pd.DataFrame(results), all_correct, all_wrong


# 6. 동일 가중치 앙상블 평가
def evaluate_ensemble(predictions):

    y_true = predictions["ResNet"]["true_label"]

    probabilities = [
        df["prob_fake"].to_numpy()
        for df in predictions.values()
    ]

    # 세 모델의 Fake 확률 평균
    avg_prob = np.mean(probabilities, axis=0)

    y_pred = (avg_prob >= 0.5).astype(int)

    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "AUROC": (
            roc_auc_score(y_true, avg_prob)
            if y_true.nunique() == 2 else np.nan
        )
    }


# 7. 모델별 추론 시간 비교
def evaluate_latency(predictions):
    results = []

    for model, df in predictions.items():
        results.append({
            "Model": model,
            "Mean Time(ms)": df["inference_ms"].mean(),
            "Median Time(ms)": df["inference_ms"].median()
        })

    return pd.DataFrame(results)

# 예측 확신도 구간별 정확도 분석
def evaluate_confidence(predictions):
    results = []

    for model, df in predictions.items():
        df = df.copy()

        # 두 클래스 중 높은 확률을 확신도로 설정
        df["confidence"] = df[
            ["prob_real", "prob_fake"]
        ].max(axis=1)

        df["correct"] = (
            df["true_label"] == df["pred_label"]
        )

        # 확신도 구간 분류
        df["confidence_group"] = pd.cut(
            df["confidence"],
            bins=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            include_lowest=True
        )

        summary = df.groupby(
            "confidence_group",
            observed=True
        ).agg(
            Count=("correct", "size"),
            Accuracy=("correct", "mean")
        ).reset_index()

        summary["Model"] = model
        results.append(summary)

    return pd.concat(results, ignore_index=True)

# 모델 간 예측 불일치율 분석
def evaluate_disagreement(predictions):
    results = []

    for model_a, model_b in combinations(predictions.keys(), 2):

        pred_a = predictions[model_a]["pred_label"]
        pred_b = predictions[model_b]["pred_label"]

        disagreement = (pred_a != pred_b)

        results.append({
            "Model A": model_a,
            "Model B": model_b,
            "Disagreement Count": disagreement.sum(),
            "Disagreement Rate": disagreement.mean()
        })

    return pd.DataFrame(results)

# 이미지별 정답 및 오답 분석
def evaluate_errors(predictions, correct):
    result = predictions["ResNet"][
        ["image_id", "true_label"]
    ].copy()

    for model, df in predictions.items():
        result[f"{model}_pred"] = df["pred_label"]
        result[f"{model}_confidence"] = df[
            ["prob_real", "prob_fake"]
        ].max(axis=1)

        result[f"{model}_correct"] = correct[model]

    result["all_wrong"] = ~correct.any(axis=1)
    result["all_correct"] = correct.all(axis=1)

    for model in correct.columns:
        others = correct.drop(columns=model)

        result[f"{model}_only_correct"] = (
            correct[model] & ~others.any(axis=1)
        )

    return result

# 8. 전체 평가 실행
def main():
    predictions = load_predictions()

    metrics = evaluate_models(predictions)
    correct = get_correct_predictions(predictions)
    oracle = evaluate_oracle(correct)

    complementary, all_correct, all_wrong = (
        evaluate_complementarity(correct)
    )

    ensemble = evaluate_ensemble(predictions)
    latency = evaluate_latency(predictions)

    print("\n[1] 모델별 성능")
    print(metrics.round(4).to_string(index=False))

    print("\n[2] Oracle Accuracy")
    print(oracle.round(4).to_string(index=False))

    print("\n[3] 상호 보완성")
    print(complementary.round(4).to_string(index=False))

    print(f"\n전체 모델 정답 비율: {all_correct:.2%}")
    print(f"전체 모델 오답 비율: {all_wrong:.2%}")

    print("\n[4] 앙상블 성능")
    print(ensemble)

    print("\n[5] 추론 시간")
    print(latency.round(4).to_string(index=False))

    best_accuracy = metrics["Accuracy"].max()
    oracle_accuracy = correct.any(axis=1).mean()

    print("\n[6] 라우터 개발 가능성")
    print(f"최고 단일 모델: {best_accuracy:.2%}")
    print(f"Oracle Accuracy: {oracle_accuracy:.2%}")
    print(f"이론적 개선 여지: {(oracle_accuracy - best_accuracy) * 100:.2f}%p")

    # 추가 분석
    confidence = evaluate_confidence(predictions)
    disagreement = evaluate_disagreement(predictions)
    errors = evaluate_errors(predictions, correct)

    print("\n[7] 확신도별 정확도")
    print(confidence.to_string(index=False))

    print("\n[8] 모델 간 예측 불일치율")
    print(disagreement.to_string(index=False))

    # 가상 데이터 결과 저장 폴더
    output_dir = BASE_DIR / "sample_results"
    output_dir.mkdir(exist_ok=True)

    metrics.to_csv(
        output_dir / "model_metrics.csv", index=False
    )
    oracle.to_csv(
        output_dir / "oracle_accuracy.csv", index=False
    )
    complementary.to_csv(
        output_dir / "complementarity.csv", index=False
    )
    confidence.to_csv(
        output_dir / "confidence_analysis.csv", index=False
    )
    disagreement.to_csv(
        output_dir / "disagreement.csv", index=False
    )
    errors.to_csv(
        output_dir / "image_analysis.csv", index=False
    )
    latency.to_csv(
        output_dir / "latency.csv", index=False
    )
    pd.DataFrame([ensemble]).to_csv(
        output_dir / "ensemble.csv", index=False
    )

    print(f"\n평가 결과 저장 완료: {output_dir}")


if __name__ == "__main__":
    main()

