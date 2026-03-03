# Super Ensemble Results

Retention rule: keep only if Val_R2/Test_R2 >= 0.75 and size <= 120.0 MB

```
                 Model Kept Delete_Reason  ModelSizeMB   Val_R2  Test_R2  Val_RMSE  Test_RMSE
Blend_CatBoost_XGBoost   No       R2<0.75          0.0 0.583483 0.583006  0.295964   0.295807
 CatBoost_RandomSearch   No       R2<0.75          0.0 0.583445 0.582990  0.295977   0.295812
  XGBoost_RandomSearch   No       R2<0.75          0.0 0.583232 0.582700  0.296053   0.295915
```

## Saved Models

No models satisfied retention rules.