# Model Comparison

Best model by validation RMSE: **LinearRegression**

## Ranking (lower Val_RMSE is better)

```
           Model  Val_RMSE  Val_MAE   Val_R2  Test_RMSE  Test_MAE  Test_R2
LinearRegression  0.295955 0.236496 0.585670   0.296505  0.237036 0.581615
    RandomForest  0.298976 0.239036 0.577167   0.299469  0.239557 0.573208
      ExtraTrees  0.299870 0.239855 0.574637   0.300483  0.240405 0.570313
```

## Saved Artifacts

- LinearRegression: `artifacts/models/LinearRegression.joblib`
- RandomForest: `artifacts/models/RandomForest.joblib`
- ExtraTrees: `artifacts/models/ExtraTrees.joblib`