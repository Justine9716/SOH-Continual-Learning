import pandas as pd

for method in ["EWC", "Incremental learning"]:
    data = pd.read_excel("Ten_runs_results.xlsx", sheet_name=method)
    data["Seed"] = data["Seed"].ffill()
    final = data.loc[data["Trained tasks"] == "A→B→C→D"]
    scores = final[[f"Task {t} (%)" for t in "ABCD"]].astype(float)
    assert len(scores) == final["Seed"].nunique() == 10
    assert scores.notna().all().all()
    acc = scores.mean(axis=1)
    bound = scores.std(ddof=1).mean()
    print(method, acc.mean(), acc.std(ddof=1), bound)