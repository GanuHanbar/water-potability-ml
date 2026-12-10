# Assignment 1: Water Potability Prediction Using Machine Learning

## Part 1 - Understand AI, ML, and DL

* **Artificial Intelligence (AI):** The broad branch of computer science dedicated to creating systems capable of performing tasks that normally require human intelligence, such as reasoning, decision-making, and problem-solving.
* **Machine Learning (ML):** A subset of AI where algorithms learn patterns directly from historical data to make predictions on unseen data without being explicitly programmed with static rules.
* **Deep Learning (DL):** A specialized subset of ML that uses multi-layered artificial neural networks to automatically extract complex patterns from large volumes of unstructured data like images, audio, and text.

### How AI, ML, and DL Are Related

```text
+-------------------------------------------------------+
| Artificial Intelligence (AI)                          |
|  +-------------------------------------------------+  |
|  | Machine Learning (ML)                           |  |
|  |  +-------------------------------------------+  |  |
|  |  | Deep Learning (DL)                        |  |  |
|  |  +-------------------------------------------+  |  |
|  +-------------------------------------------------+  |
+-------------------------------------------------------+
```

#### Why Learning ML Is Useful Today
Modern industries collect massive amounts of data every second. Machine Learning enables organizations to automate complex analytical decisions, detect subtle patterns that humans miss, and build scalable, data-driven solutions across healthcare, finance, and environmental monitoring.

#### 2 Real-World Examples of ML
1. Water Quality & Environmental Monitoring: Predicting whether water samples are safe for human consumption based on chemical sensor readings.

2. Email Spam Filtering: Automatically classifying incoming emails as spam or legitimate based on message content and sender behavior.


# Part 2 - Choose Your Problem

1. Dataset: Water Potability Dataset (water_potability.csv from Kaggle — 3,276 samples, 10 columns).

2. Supervised or Unsupervised: Supervised Learning, because each water sample has a known historical label (Potability).

3. Classification or Regression: Binary Classification, predicting whether water is Potable (1 = Safe to drink) or Not Potable (0 = Unsafe).

4. Target Variable: Potability.

5. What Success Looks Like: High overall Accuracy paired with strong Precision and Recall, especially minimizing False Positives (falsely classifying unsafe water as safe to drink).


# Part 3 - Choose an Algorithm

1. Logistic Regression: A fast, linear baseline classifier, though it struggles when safe vs. unsafe ranges are non-linear (such as pH needing to stay strictly between 6.5 and 8.5).

2. Decision Tree Classifier: Captures non-linear chemical threshold rules naturally without linear assumptions.

3. Random Forest Classifier: An ensemble of multiple decision trees that reduces overfitting and captures complex interactions among chemical features.

4. Chosen Algorithm: Random Forest Classifier. I selected it because water safety depends on non-linear thresholds across multiple chemical indicators (ph, Sulfate, Hardness, Solids), where tree ensembles outperform linear classifiers.

### Middle Markdown Cell (Place Above Pipeline Code — Covers Parts 4, 5 & 6 Explanations)
Click **`+ Markdown`** right above your `ColumnTransformer` / `Pipeline` cell and paste:

```markdown
## Preprocessing & Pipeline Explanations (Parts 4, 5 & 6)

* **Why Do We Split Data Before Preprocessing?**
  Splitting into 80% training and 20% testing *before* imputing or scaling prevents **data leakage**. If we compute median values or scaling statistics on the whole dataset first, information from the test set leaks into training, producing overly optimistic scores that do not generalize to real-world data.
* **What Does Scaling Do and Why Is It Important?**
  `StandardScaler` centers every numerical feature to a mean of `0` and standard deviation of `1`. In this dataset, `Solids` reaches values above `50,000` while `ph` ranges from `0` to `14`. Scaling puts all chemical measurements on a uniform scale so large-magnitude columns do not dominate smaller ones.
* **How Does a Pipeline Help Prevent Data Leakage?**
  A Scikit-Learn `Pipeline` chains preprocessing transformers and the classifier together. Calling `.fit(X_train, y_train)` computes medians and scaling parameters **only** on `X_train`, and calling `.predict(X_test)` automatically applies those exact stored training statistics to `X_test` without refitting.


  ## Part 7 - Model Evaluation & Interpretation

* **Is your model good?**
  As a baseline model on a challenging, noisy environmental dataset, it achieves **66.77% accuracy** and performs strongly at detecting unsafe water (**89% recall** and **0.77 F1-score** for `Not Potable (0)`), correctly flagging 355 out of 400 unsafe samples.
* **Where does it fail?**
  The model has low recall (**32%**) on `Potable (1)` samples—it misclassified 173 safe water samples as unsafe (False Negatives) and misclassified 45 unsafe water samples as safe (False Positives). Because the dataset has more unsafe samples (~61%) than safe samples (~39%) and relies on median imputation for missing `ph` and `Sulfate` values, the model predicts conservatively toward `Not Potable (0)`.
* **How can you improve it?**
  1. **Class-Specific Imputation:** Impute missing `ph` and `Sulfate` values using group medians or `KNNImputer` instead of a single global median.
  2. **Handle Class Imbalance:** Test `class_weight="balanced"` in `RandomForestClassifier` or SMOTE oversampling to improve recall on safe water (`1`).
  3. **Hyperparameter Tuning & Gradient Boosting:** Tune `max_depth` and `min_samples_split` using `GridSearchCV`, or compare against `XGBoost` / `GradientBoostingClassifier`.

  ---

## Dataset Reference
* **Dataset:** [Water Potability Dataset on Kaggle](https://www.kaggle.com/datasets/adityakadiwal/water-potability) (by Aditya Kadiwal — 3,276 samples, 10 columns)

## Project Summary & Key Results
* **Workflow:** Performed Exploratory Data Analysis (EDA), applied an 80/20 stratified train-test split before preprocessing to prevent data leakage, and built an end-to-end Scikit-Learn `Pipeline` combining `SimpleImputer(strategy="median")`, `StandardScaler()`, and a `RandomForestClassifier` (200 trees).
* **Evaluation Metrics (Unseen Test Set — 656 samples):**
  * **Overall Accuracy:** `66.77%`
  * **Not Potable (`0` — Unsafe):** Precision `0.67` | Recall `0.89` | F1-Score `0.77` (355/400 caught)
  * **Potable (`1` — Safe):** Precision `0.65` | Recall `0.32` | F1-Score `0.43` (83/256 caught)
* **Key Takeaway:** The model acts as a conservative safety filter—catching 89% of unsafe water samples—while demonstrating how missing chemical readings (`Sulfate` ~24% missing, `ph` ~15% missing) and class imbalance (`~61%` unsafe vs. `~39%` safe) impact recall on potable water.

## Project Write-Up

Access to clean drinking water is a critical real-world challenge, so for my first end-to-end Machine Learning project, I built a binary classification model to predict whether water samples are safe for human consumption (`Potability`) based on 9 chemical indicators—including pH, hardness, sulfates, chloramines, and turbidity.

Using Scikit-Learn, I structured the entire workflow around leak-free preprocessing: performing an 80/20 stratified train-test split first, then combining `SimpleImputer` and `StandardScaler` inside a `ColumnTransformer` and `Pipeline` paired with a 200-tree `RandomForestClassifier`. On unseen test data, the model achieved **66.77% accuracy** and **89% recall** on non-potable water.

**One interesting insight** from the data was how non-linear water safety is. Individual chemical metrics showed almost zero linear correlation with potability—for example, water is only safe within a narrow pH window (6.5 to 8.5), meaning values that are either too acidic or too alkaline are both unsafe. Tree-based ensembles capture these threshold boundaries far better than linear models.

**One surprising thing I learned** was how much missing data and class imbalance shape model behavior. Nearly a quarter of `Sulfate` readings and 15% of `ph` values were missing, and 61% of samples were non-potable. Looking at the Confusion Matrix taught me that accuracy alone never tells the full story—understanding false positives versus false negatives is what truly matters in real-world safety applications.
