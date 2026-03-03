# Improved Model Comparison

Retention rule: keep model only if Val_R2 and Test_R2 >= 0.75 and size <= 120.0 MB

## Results

```
             Model  Val_R2  Test_R2  Val_RMSE  Test_RMSE
      XGBoost_Hist   0.581187 0.566983  0.297576   0.300370
RandomForest_Tuned   0.580414 0.565741  0.297851   0.300800
  ExtraTrees_Tuned   0.573731 0.561658  0.300213   0.302211
```

## Saved Models

No models satisfied the retention rule.