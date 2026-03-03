# Optuna-Tuned Model Comparison

Retention rule: keep model only if Val_R2 and Test_R2 >= 0.75 and size <= 120.0 MB

## Results

```
          Model Kept Delete_Reason  Best_Val_R2_From_Study  ModelSizeMB   Val_R2  Test_R2
CatBoost_Optuna   No       R2<0.75                0.582774          0.0 0.582774 0.582419
 XGBoost_Optuna   No       R2<0.75                0.581927          0.0 0.581927 0.581649
```

## Saved Models

No models satisfied the retention rule.