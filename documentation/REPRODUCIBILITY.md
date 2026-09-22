\# Reproducibility Guide



\## Environment



The experiment was developed on Windows using Python 3.12.



A Python virtual environment was used.



The package versions used for the experiment are listed in:



requirements.txt



\## Project Structure



src/

&#x20;   prepare\_meatfresh.py

&#x20;   train\_meatfresh.py



results/

&#x20;   Training and evaluation results



documentation/

&#x20;   Dataset and experiment documentation



\## Dataset Preparation



The dataset must be downloaded separately from:



https://www.kaggle.com/datasets/vinayakshanawad/meat-freshness-image-dataset



The original dataset should not be committed to this repository.



Run:



python src\\prepare\_meatfresh.py



The preparation script:



1\. Reads the original CSV labels.

2\. Removes whitespace from CSV column names.

3\. Selects Fresh and Spoiled images.

4\. Excludes Half-Fresh.

5\. Maps Fresh to 0.

6\. Maps Spoiled to 1.

7\. Performs a stratified 15% validation split.

8\. Uses random seed 42.

9\. Preserves the supplied holdout set for final evaluation.



\## Training



After preparing the dataset, run:



python src\\train\_meatfresh.py



The training script uses:



\- 224 × 224 input images

\- Batch size 32

\- Maximum 20 epochs

\- Random seed 42

\- Adam optimizer

\- Initial learning rate 0.0001

\- Gradient clipping

\- ReduceLROnPlateau

\- EarlyStopping

\- Binary cross-entropy

\- Binary accuracy



\## Results



The final documented experiment produced:



Test loss:

0.0548



Test accuracy:

97.95%



Holdout samples:

292



Confusion matrix:



\[\[175, 3],

&#x20;\[  3, 111]]



The saved plots and evaluation files are located in:



results/



\## Important



The dataset itself is not included in this GitHub repository.



The final trained model is also not included by default because trained model files can be large.



The repository is intended to preserve the source code, methodology, configuration, results, and documentation needed to understand and reproduce the experiment.

