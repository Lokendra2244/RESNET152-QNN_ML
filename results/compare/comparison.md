| Model | seeds | Test acc % | Balanced acc % | AUC (malignant) | Recall malignant % | Recall benign % | Trainable params | wall s/epoch* | Peak GPU MB |
|---|---|---|---|---|---|---|---|---|---|
| Classical ResNet152 (linear head) | 3 | 72.7 ± 0.8 | 71.8 ± 1.1 | 0.780 ± 0.012 | 68.0 ± 2.7 | 75.6 ± 0.9 | 55,582,722 | 10.5 ± 0.0 | 2484 |
| Hybrid: ResNet152 + 8-qubit QNN head | 3 | 70.8 ± 1.5 | 70.2 ± 1.5 | 0.768 ± 0.005 | 67.3 ± 3.0 | 73.0 ± 2.5 | 16,458 | 13.3 ± 2.9 | 522 |
| Control: same head, circuit -> Linear(8,8)+tanh | 3 | 70.0 ± 0.6 | 70.4 ± 1.0 | 0.780 ± 0.014 | 72.1 ± 4.5 | 68.7 ± 2.9 | 16,482 | 13.1 ± 2.9 | 522 |

Test set: official CBIS-DDSM Mass test split (378 ROI crops, 147 malignant, 201 patients).
Mean ± std over seeds; checkpoint = lowest val loss (patient-grouped val split).
*wall s/epoch (train+val) is measured while other runs shared the GPU (run_all.sh overlaps jobs), so it is only indicative; use profile_hybrid.py for clean timing.

```
seed 42 hybrid vs classical: only-classical-correct=22, only-hybrid-correct=12, McNemar exact p=0.121, acc(hybrid)-acc(classical) 95% bootstrap CI [-5.8, +0.3] pp
seed 43 hybrid vs classical: only-classical-correct=11, only-hybrid-correct=7, McNemar exact p=0.481, acc(hybrid)-acc(classical) 95% bootstrap CI [-3.2, +1.1] pp
seed 44 hybrid vs classical: only-classical-correct=16, only-hybrid-correct=9, McNemar exact p=0.230, acc(hybrid)-acc(classical) 95% bootstrap CI [-4.2, +0.8] pp
seed 42 hctrl vs classical: only-classical-correct=13, only-hctrl-correct=6, McNemar exact p=0.167, acc(hctrl)-acc(classical) 95% bootstrap CI [-4.0, +0.5] pp
seed 43 hctrl vs classical: only-classical-correct=21, only-hctrl-correct=9, McNemar exact p=0.043, acc(hctrl)-acc(classical) 95% bootstrap CI [-6.1, -0.5] pp
seed 44 hctrl vs classical: only-classical-correct=18, only-hctrl-correct=7, McNemar exact p=0.043, acc(hctrl)-acc(classical) 95% bootstrap CI [-5.6, -0.5] pp
seed 42 hybrid vs hctrl: only-hctrl-correct=19, only-hybrid-correct=16, McNemar exact p=0.736, acc(hybrid)-acc(hctrl) 95% bootstrap CI [-4.0, +2.1] pp
seed 43 hybrid vs hctrl: only-hctrl-correct=12, only-hybrid-correct=20, McNemar exact p=0.215, acc(hybrid)-acc(hctrl) 95% bootstrap CI [-0.8, +5.0] pp
seed 44 hybrid vs hctrl: only-hctrl-correct=13, only-hybrid-correct=17, McNemar exact p=0.585, acc(hybrid)-acc(hctrl) 95% bootstrap CI [-1.6, +4.0] pp
(9 paired tests; Bonferroni threshold for alpha=0.05 is p<0.0056)
```
