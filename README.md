\# Spoilage Detection System for Food Safety



A computer-vision-based food spoilage detection system developed as part of a university engineering project.



The original project explored the combination of:



\- Computer vision

\- Convolutional Neural Networks (CNN)

\- Gas sensors

\- Arduino/ESP32

\- Mobile application communication



The current repository focuses on the CNN/computer-vision component and preserves the methodology, experiments, results, and reproducibility information.



\---



\# Current CNN Experiment



The current experiment performs binary image classification:



\*\*Fresh vs Spoiled\*\*



The model uses the Meat Freshness Image Dataset.



The original Half-Fresh class is excluded from the binary experiment rather than being relabeled as Spoiled.



\## Final Dataset



| Category | Images |

|---|---:|

| Fresh | 853 |

| Spoiled | 624 |

| Total used | 1,477 |



Dataset split:



| Set | Fresh | Spoiled | Total |

|---|---:|---:|---:|

| Training | 574 | 433 | 1,007 |

| Validation | 101 | 77 | 178 |

| Holdout/Test | 178 | 114 | 292 |



\---



\# CNN Configuration



| Parameter | Value |

|---|---|

| Image size | 224 × 224 |

| Batch size | 32 |

| Maximum epochs | 20 |

| Random seed | 42 |

| Optimizer | Adam |

| Initial learning rate | 0.0001 |

| Loss | Binary cross-entropy |

| Output activation | Sigmoid |

| Gradient clipping | clipnorm=1.0 |

| Early stopping | Yes |

| Learning-rate reduction | Yes |



\---



\# Model Architecture



The CNN consists of:



1\. Rescaling

2\. Conv2D (32 filters)

3\. MaxPooling

4\. Conv2D (64 filters)

5\. MaxPooling

6\. Conv2D (128 filters)

7\. MaxPooling

8\. Flatten

9\. Dense (128 units, ReLU)

10\. Dropout (0.5)

11\. Dense (1 unit, sigmoid)



The model performs binary classification.



Class mapping:



```text

0 = Fresh

1 = Spoiled

