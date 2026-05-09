# verify_cell.py
from ml_performance_heatmap import MLPerformanceHeatmapGenerator
import pandas as pd

# Pick one route and one model exactly as shown on the heatmap
ROUTE = "bellandur_to_devarabisahalli"  # e.g., "marthahalli_to_bellandur"
MODEL = "Ensemble"                      # one of: "XGBoost","SARIMA","CNN-LSTM","Ensemble"

gen = MLPerformanceHeatmapGenerator()

rows = []
for is_weekend in [False, True]:
    for hour in range(8, 21):  # 8..20
        actual = gen.get_historical_pcu(ROUTE, hour, is_weekend)
        pred = gen.get_ml_prediction(ROUTE, hour, MODEL, is_weekend)
        if actual and actual > 0:
            acc = max(0, min(100, 100 - abs(pred - actual) / actual * 100))
            rows.append({
                "route": ROUTE,
                "model": MODEL,
                "is_weekend": is_weekend,
                "hour": hour,
                "actual_pcu": round(float(actual), 3),
                "pred_pcu": round(float(pred), 3),
                "hour_accuracy_%": round(float(acc), 2),
            })

df = pd.DataFrame(rows)
weekday_avg = df[df.is_weekend == False]["hour_accuracy_%"].mean() if not df[df.is_weekend == False].empty else float("nan")
weekend_avg = df[df.is_weekend == True]["hour_accuracy_%"].mean() if not df[df.is_weekend == True].empty else float("nan")
cell_value = (weekday_avg + weekend_avg) / 2

print(f"Weekday accuracy avg: {weekday_avg:.1f}%")
print(f"Weekend accuracy avg: {weekend_avg:.1f}%")
print(f"Heatmap cell (avg of both): {cell_value:.1f}%")

df.to_csv(f"results/verification_{ROUTE}_{MODEL}.csv", index=False)
print(f"Wrote per-hour verification to results/verification_{ROUTE}_{MODEL}.csv")