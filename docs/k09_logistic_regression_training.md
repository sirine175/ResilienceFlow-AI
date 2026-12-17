# K09 - Logistic Regression training

## Experimental methodology

- Three prediction horizons: 60, 180, 300 seconds.
- Standard and balanced variants.
- L2 regularization with C=1.
- LBFGS optimization.
- Train-only preprocessing reused without refitting.
- Six models successfully trained and serialized.

## Training diagnostics

| Horizon | Variant | Iterations | Precision | Recall | F1 | ROC-AUC | AP |
|---|---|---:|---:|---:|---:|---:|---:|
| 60s | standard | 158 | 0.7774 | 0.4579 | 0.5764 | 0.9633 | 0.6723 |
| 60s | balanced | 271 | 0.2575 | 0.9217 | 0.4026 | 0.9715 | 0.5407 |
| 180s | standard | 148 | 0.8567 | 0.7404 | 0.7943 | 0.9661 | 0.8739 |
| 180s | balanced | 202 | 0.5682 | 0.8933 | 0.6946 | 0.9714 | 0.8512 |
| 300s | standard | 111 | 0.9022 | 0.8043 | 0.8504 | 0.9621 | 0.9162 |
| 300s | balanced | 121 | 0.7660 | 0.8774 | 0.8179 | 0.9663 | 0.9150 |

## Scientific limitations

- Metrics are computed on training observations.
- They do not establish generalization performance.
- The 0.5 threshold is for diagnostics only.
- Weighted probability outputs are not calibrated risks.
- Correlated features complicate coefficient interpretation.
- No model has been selected using Validation.
- Test remains locked.
