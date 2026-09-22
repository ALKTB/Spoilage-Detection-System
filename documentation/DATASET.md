\# Dataset Documentation



\## Dataset



The project uses the \*\*Meat Freshness Image Dataset\*\*.



Original dataset source:



https://www.kaggle.com/datasets/vinayakshanawad/meat-freshness-image-dataset



The original dataset contains three categories:



\- Fresh

\- Half-Fresh

\- Spoiled



The dataset contains 2,266 images in total.



\## Binary Classification Experiment



The objective of the current CNN experiment is binary food-spoilage classification.



The following mapping was used:



| Original Class | Binary Label |

|---|---:|

| Fresh | 0 |

| Spoiled | 1 |



The \*\*Half-Fresh\*\* class was excluded from the binary experiment.



Half-Fresh was not relabeled as Spoiled because doing so would create a new interpretation of the original dataset labels.



\## Images Used



After excluding Half-Fresh:



\- Fresh: 853 images

\- Spoiled: 624 images

\- Total used: 1,477 images



\## Dataset Split



The original training portion was divided into training and validation subsets using a stratified split with random seed 42.



The original holdout/validation dataset supplied with the dataset was retained as the final untouched test/holdout set.



\### Training



\- Fresh: 574

\- Spoiled: 433

\- Total: 1,007



\### Validation



\- Fresh: 101

\- Spoiled: 77

\- Total: 178



\### Final Holdout/Test



\- Fresh: 178

\- Spoiled: 114

\- Total: 292



\## Important Reproducibility Information



Random seed:



42



Validation size:



15% of the binary subset from the original training portion.



The final 292-image holdout set was not used for training.



\## Dataset Limitation



The dataset is based on meat freshness classification and therefore the resulting model should not automatically be interpreted as a universal classifier for every type of food.



Further experiments would be required for other food categories.

