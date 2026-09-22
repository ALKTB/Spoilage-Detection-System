\# Experiment History



This document records the major experiments performed during development so that future work does not lose the reasoning behind the final model.



\---



\# 1. Original Project



The original university project was titled:



\*\*Spoilage Detection System for Food Safety\*\*



The original concept combined:



\- Computer vision

\- CNN image classification

\- Gas sensors

\- Arduino

\- ESP32

\- Mobile application communication



The original hardware implementation is no longer available.



The current repository focuses on the computer-vision/CNN algorithm.



\---



\# 2. Original CNN Information



The original project used a CNN for binary classification of food images into:



\- Spoiled

\- Non-spoiled



The original project documentation stated that the CNN was trained for 20 epochs.



The original exact CNN source code was lost.



Therefore, the current repository documents a rebuilt and reproducible CNN implementation rather than claiming that the current code is the original lost source code.



\---



\# 3. First Dataset Experiment



A dataset containing sequential images of meat freshness was initially used.



The images represented the same meat sample changing over time.



This created an important methodological issue.



\## Random Split



A random train/validation/test split produced:



\*\*100% test accuracy\*\*



However, because sequential images from the same meat sample could appear in both training and testing, this result was considered potentially misleading.



\## Temporal Split



A chronological split was then performed so that earlier images were used for training and later images were used for testing.



Results:



\*\*50.35% test accuracy\*\*



Confusion matrix:



\[\[1, 142],

&#x20;\[0, 143]]



This demonstrated that the model did not generalize well when tested on later stages of the same time sequence.



This experiment is retained as an important methodological lesson and should not be hidden.



\---



\# 4. Meat Freshness Image Dataset



A second dataset was selected for a more appropriate binary experiment.



The dataset contains:



\- Fresh

\- Half-Fresh

\- Spoiled



For the binary experiment:



\- Fresh = 0

\- Spoiled = 1

\- Half-Fresh = excluded



This resulted in:



1,477 images used in the binary experiment.



\---



\# 5. Initial Meat Freshness CNN Experiment



The first CNN configuration used:



\- Image size: 224 × 224

\- Batch size: 32

\- Epochs: 20

\- Random seed: 42

\- Adam optimizer

\- Binary cross-entropy loss



The initial experiment achieved:



\*\*91.10% holdout/test accuracy\*\*



Confusion matrix:



\[\[152, 26],

&#x20;\[  0, 114]]



The model detected all 114 spoiled images but incorrectly classified 26 fresh images as spoiled.



The training history also showed a significant validation instability around epoch 16.



\---



\# 6. Stabilized CNN Experiment



The training configuration was subsequently stabilized.



Changes included:



\- Initial Adam learning rate: 0.0001

\- Gradient clipping using clipnorm=1.0

\- ReduceLROnPlateau

\- Learning-rate reduction factor: 0.5

\- ReduceLROnPlateau patience: 2

\- Minimum learning rate: 1e-7

\- EarlyStopping

\- EarlyStopping patience: 5

\- Restore best weights: enabled

\- Model checkpoint monitored validation loss rather than validation accuracy



The model was still trained for a maximum of 20 epochs.



\---



\# 7. Final Stabilized Result



The stabilized experiment achieved:



\*\*97.95% test/holdout accuracy\*\*



Test loss:



\*\*0.0548\*\*



Confusion matrix:



\[\[175, 3],

&#x20;\[  3, 111]]



Classification report:



Fresh:

\- Precision: 0.9831

\- Recall: 0.9831

\- F1-score: 0.9831

\- Support: 178



Spoiled:

\- Precision: 0.9737

\- Recall: 0.9737

\- F1-score: 0.9737

\- Support: 114



Overall accuracy:



\*\*97.95%\*\*



Total holdout images:



\*\*292\*\*



\---



\# 8. Important Interpretation



The 97.95% result belongs specifically to the stabilized training configuration documented in this repository.



It should not be mixed with the earlier 91.10% experiment.



The earlier 91.10% experiment was the baseline configuration.



The 97.95% experiment is a separate stabilized configuration.



\---



\# 9. Current Official Experiment



Unless a future experiment supersedes it, the current repository treats the following as the official documented CNN experiment:



Dataset:

Meat Freshness Image Dataset



Classes:

Fresh vs Spoiled



Half-Fresh:

Excluded



Image size:

224 × 224



Batch size:

32



Maximum epochs:

20



Random seed:

42



Optimizer:

Adam



Initial learning rate:

0.0001



Gradient clipping:

clipnorm=1.0



Loss:

Binary cross-entropy



Final holdout:

292 images



Test accuracy:

97.95%



\---



\# 10. Future Work



Possible future experiments include:



\- Testing additional food types

\- Including the Half-Fresh class as a separate third class

\- Testing cross-dataset generalization

\- Testing images captured under refrigerator/camera conditions

\- Testing different CNN architectures

\- Data augmentation

\- Transfer learning

\- External validation using an independent dataset

\- Reintegrating gas-sensor information if hardware becomes available

