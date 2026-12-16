# Week 2: Supervised Machine Learning Models

**Internship:** Cognifyz Technologies  
**Language:** Python | **Library:** Scikit-learn

## Project summary
This project builds regression and classification models, trains them, makes predictions, evaluates performance, and compares results.

## Three objectives

### Objective 1 - Implement supervised learning algorithms
Five required algorithms are covered:
1. Linear Regression - predicts continuous numerical values.
2. Logistic Regression - predicts categories/classes.
3. Decision Tree - makes predictions using decision rules.
4. Random Forest - combines multiple decision trees.
5. K-Nearest Neighbors (KNN) - predicts using nearby data points.

Linear Regression is used for regression. Logistic Regression is used for classification. Decision Tree, Random Forest, and KNN are implemented for both tasks.

### Objective 2 - Model training, prediction, and evaluation
The program loads datasets, splits each into 80% training and 20% testing data, trains models with `fit()`, predicts with `predict()`, and evaluates the results.

### Objective 3 - Train at least two models and compare performance
Four models are trained and compared for each task.

Regression metrics:
- MAE: average absolute error; lower is better.
- MSE: average squared error; lower is better.
- RMSE: square root of MSE; lower is better.
- R2 Score: explained variation; generally higher is better.

Classification metrics:
- Accuracy: fraction of correct predictions.
- Precision: how many predicted positives are correct.
- Recall: how many actual positives are identified.
- F1 Score: balance between precision and recall.

## Datasets
- Diabetes dataset from Scikit-learn for regression.
- Breast Cancer Wisconsin dataset from Scikit-learn for classification.

No manual dataset download is needed. The breast cancer dataset is for educational machine-learning practice only, not medical diagnosis.

## Folder structure
```text
Week_2_Supervised_ML_Models/
|-- main.py
|-- requirements.txt
|-- README.md
|-- .gitignore
`-- output/  (generated after running)
    |-- regression_results.csv
    |-- classification_results.csv
    |-- regression_comparison.png
    |-- classification_comparison.png
    `-- classification_confusion_matrix.png
```

## Run in VS Code (Windows)
1. Extract the ZIP.
2. Open the extracted folder in VS Code.
3. Open Terminal > New Terminal.
4. Create a virtual environment:
   ```powershell
   py -3.11 -m venv venv
   ```
   If Python 3.11 is unavailable, use `python -m venv venv`.
5. Activate it:
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```
   If PowerShell blocks activation, run:
   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   ```
   Then activate again.
6. Install libraries:
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
7. Run:
   ```powershell
   python main.py
   ```

The terminal prints comparison tables. CSV files and charts are saved in `output/`.

## Upload to GitHub
Create a new empty GitHub repository named `Week_2_Supervised_ML_Models`. In the VS Code terminal, from the project folder run:

```powershell
git init
git add .
git commit -m "Complete Week 2 supervised machine learning task"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/Week_2_Supervised_ML_Models.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username and use the repository URL shown by GitHub.

If `remote origin already exists`, use:
```powershell
git remote set-url origin https://github.com/YOUR-USERNAME/Week_2_Supervised_ML_Models.git
git push -u origin main
```

## Expected output
The program trains regression and classification models, prints evaluation metrics, saves comparison CSV files and PNG graphs, and saves a confusion matrix for the best classification model by F1 score. Metric values are calculated on your computer and may vary slightly with library versions.
