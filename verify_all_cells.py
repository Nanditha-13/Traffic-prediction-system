"""
Verify all heatmap cells by recomputing accuracy from processed CSVs and model outputs.
Writes:
- results/verification_summary.csv (one row per route × model)
- results/verification_details/<route>__<model>.csv (hour-by-hour breakdown)
"""

import os
import pandas as pd
from ml_performance_heatmap import MLPerformanceHeatmapGenerator


def verify_all():
    generator = MLPerformanceHeatmapGenerator()

    # Same model types and routes used by the heatmap
    model_types = ["XGBoost", "SARIMA", "CNN-LSTM", "Ensemble"]
    if generator.route_stats:
        routes = list(generator.route_stats.keys())
    else:
        routes = [
            "bellandur_to_devarabisahalli",
            "bellandur_to_marthahalli",
            "bellandur_to_shobha_iris",
            "marthahalli_to_bellandur",
            "marthahalli_to_intel",
            "marthahalli_to_shobha_iris",
            "bellandur_to_intel",
            "marthahalli_to_devarabisahalli",
            "external_to_devarabisahalli",
            "devarabisahalli_to_external",
            "external_to_shobha_iris",
            "shobha_iris_to_external",
        ]

    summary_rows = []
    details_dir = os.path.join(generator.results_dir, "verification_details")
    os.makedirs(details_dir, exist_ok=True)

    for route in routes:
        for model in model_types:
            per_hour = []
            for is_weekend in [False, True]:
                for hour in range(8, 21):  # 08..20
                    actual = generator.get_historical_pcu(route, hour, is_weekend)
                    pred = generator.get_ml_prediction(route, hour, model, is_weekend)
                    if actual and actual > 0:
                        acc = 100 - abs(pred - actual) / actual * 100
                        acc = max(0.0, min(100.0, acc))
                        per_hour.append({
                            "route": route,
                            "model": model,
                            "is_weekend": is_weekend,
                            "hour": hour,
                            "actual_pcu": float(actual),
                            "pred_pcu": float(pred),
                            "hour_accuracy_%": float(round(acc, 4)),
                        })

            if per_hour:
                df = pd.DataFrame(per_hour)
                wd = df[df.is_weekend == False]["hour_accuracy_%"].mean() if not df[df.is_weekend == False].empty else float("nan")
                we = df[df.is_weekend == True]["hour_accuracy_%"].mean() if not df[df.is_weekend == True].empty else float("nan")
                cell = (wd + we) / 2 if (pd.notna(wd) and pd.notna(we)) else wd if pd.notna(wd) else we

                # Save details
                safe_route = route.replace("/", "_")
                safe_model = model.replace("/", "_")
                out_path = os.path.join(details_dir, f"{safe_route}__{safe_model}.csv")
                df.to_csv(out_path, index=False)

                summary_rows.append({
                    "route": route,
                    "model": model,
                    "weekday_avg_%": round(wd, 2) if pd.notna(wd) else None,
                    "weekend_avg_%": round(we, 2) if pd.notna(we) else None,
                    "cell_value_%": round(cell, 2) if pd.notna(cell) else None,
                    "num_hours_used": len(df),
                })
            else:
                summary_rows.append({
                    "route": route,
                    "model": model,
                    "weekday_avg_%": None,
                    "weekend_avg_%": None,
                    "cell_value_%": None,
                    "num_hours_used": 0,
                })

    summary_df = pd.DataFrame(summary_rows)
    out_summary = os.path.join(generator.results_dir, "verification_summary.csv")
    summary_df.to_csv(out_summary, index=False)
    print(f"Wrote summary to {out_summary}")
    print(f"Wrote details to {details_dir}")


if __name__ == "__main__":
    verify_all()


