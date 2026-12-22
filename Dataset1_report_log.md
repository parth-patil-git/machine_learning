# Dataset 1: FARS Classification — Working Report Log

## Data loading and initial exploration

**What I did:** Loaded `fars.csv` with pandas and inspected its dimensions, column names and data types, missing values, target distribution, summary statistics, and duplicate rows.

**Why:** These checks establish the dataset’s structure and help identify data-quality issues, class imbalance, and preprocessing needs before model training.

**Findings:**
- The dataset contains 100,959 rows and 30 columns: 29 candidate features and `INJURY_SEVERITY` as the target.
- Pandas reported no literal missing (`NaN`) values. Values such as `Unknown`, `Not reported`, and `Not applicable` are present, so their meaning still needs investigation.
- The target has six classes. `Fatal_Injury` is the largest class (42,116 rows; about 41.7%); `Unknown` is the smallest (1,200 rows; about 1.2%). The class distribution is imbalanced.
- The data contains 7,964 duplicate rows according to `df.duplicated().sum()`. Whether these should be removed or handled with grouped splitting has not yet been decided.
- Most features are categorical. Some numeric-looking test-result columns include values such as 96, 99, and 999; their code meanings need checking before treating them as continuous measurements.
- `HISPANIC_ORIGIN` and `RACE` include a `Not_a_Fatality_(Not_Applicable)` value. This may reveal information about the target and needs a leakage check before these fields are used.

**Decisions still to make:**
1. Check the dataset documentation for special numeric codes and “Unknown” target values.
2. Investigate duplicate rows and choose a documented strategy before splitting.
3. Check whether candidate predictors are available at the time the intended prediction would be made; investigate possible target leakage.
4. Choose a stratified holdout and cross-validation strategy.

Evaluation design: The primary task is to estimate the recorded injury-severity category from information available at the crash scene, before hospital transport and alcohol/drug testing. HISPANIC_ORIGIN and RACE were excluded because their Not_a_Fatality_(Not_Applicable) values directly reveal non-fatal target classes. Hospital-transport and testing fields were excluded because they are downstream of the intended prediction point. Exact duplicate rows will be retained but grouped so copies cannot appear on opposite sides of the train/test or cross-validation split. The Unknown target class will be retained initially, so results describe prediction of the recorded category rather than the underlying severity when it is unknown.

Record the prediction scenario, the excluded columns and why, and that Unknown remains a target class for the initial evaluation. After running this cell, add its group-count results too.

We refined the duplicate strategy: group exact duplicate original records together, rather than grouping records that merely share the reduced predictor profile. This preserves legitimate cases where the same predictors have different labels.

The initial class-weighted logistic-regression pipeline achieved the scores above in five-fold grouped cross-validation. Record them as the baseline, and note that tuning C is the next experiment.

Logistic Regression achieved macro F1 0.3764, balanced accuracy 0.4580, and accuracy 0.4680. Random Forest achieved macro F1 0.3786, balanced accuracy 0.4519, and accuracy 0.4707. The forest had slightly higher macro F1 and accuracy; logistic regression had higher balanced accuracy. Differences were small, and performance varied by class, so neither model was best on every measure. Both struggled with some classes; results for Unknown should be interpreted cautiously because the test set contained only 186 such examples. The held-out test set was used for final evaluation, not further tuning.

---------------------------------------------------------------------------------------------------------------

Dataset 1: FARS injury-severity classification
Aim and exploratory data analysis
This project investigates whether a person’s recorded injury-severity category in the FARS dataset can be classified from other recorded characteristics. The CSV contains 100,959 records and 30 columns: 29 candidate predictors and the target, INJURY_SEVERITY. The task is a six-class classification problem. The classes are Fatal_Injury, Incapaciting_Injury, No_Injury, Nonincapaciting_Evident_Injury, Possible_Injury, and Unknown.

The target distribution is imbalanced. Fatal_Injury is the largest class, with 42,116 records (41.7%); Unknown is the smallest, with 1,200 records (1.2%). This imbalance means accuracy alone could conceal poor performance on less frequent classes. The EDA also found 7,964 extra copies of exact duplicate rows. There were no literal missing values according to pandas, although values such as “Unknown,” “Not reported,” and “Not applicable” occur and may encode unavailable or inapplicable information. These are not automatically equivalent to missing values and should be interpreted using the dataset documentation where possible.

AGE is numeric, with a median of 32 and an observed range from 0 to 99. The age distribution plot helps show how records are spread across the observed range. Values at the endpoints should not be given a substantive interpretation without checking the FARS codebook. Most other fields are categorical, including state, person type, seating position, restraint use, airbag deployment, and related factors.

Prediction scenario and feature preparation
The prediction scenario was defined as estimating the recorded injury-severity category without using fields that either reveal the target or are only available later in the response or investigation process. Cross-tabulations showed that HISPANIC_ORIGIN and RACE contain Not_a_Fatality_(Not_Applicable) for all records in the known non-fatal classes. These fields would therefore allow a model to infer fatal versus non-fatal status directly. They were excluded to prevent target leakage.

TAKEN_TO_HOSPITAL was also excluded because it is strongly associated with severity and is determined after initial scene assessment. Alcohol- and drug-involvement, testing-method, test-type, and test-result fields were excluded because they relate to later testing or investigation. The test-result columns also contained frequent numeric codes such as 96, 99, and 999; without verifying their meanings, treating them as continuous measurements could be misleading.

The target column was retained as y, while the remaining 14 selected predictors were stored in X. The Unknown target class was retained. Consequently, the models are evaluated on their ability to predict the recorded label, not to recover the underlying severity when it was unknown. The prediction scenario is an analytical framing; the timing and availability of every remaining recorded feature should be checked against the data documentation before making claims about real-time deployment.

Duplicate-aware split and evaluation design
The duplicate rows were retained because identical recorded values do not prove that two records refer to the same person, and the dataset supplied no person identifier to resolve this. Instead, a hash of each complete original row was used as a group identifier for splitting. This ensured exact duplicate full records did not cross between training and test partitions. Rows that merely shared the selected predictor values were not treated as exact duplicates, because some such profiles had different target labels.

A stratified grouped split assigned 80,895 records (80.1%) to the training set and 20,064 (19.9%) to the held-out test set. No exact duplicate groups were shared between the partitions, and the class proportions were broadly similar. Five-fold StratifiedGroupKFold cross-validation was used on the training set for model comparison and hyperparameter selection. The test set was held aside until the final evaluation.

The main selection metric was macro F1, which averages F1 across classes and gives each class equal weight. Balanced accuracy, accuracy, per-class precision and recall, and confusion matrices were also reported. This combination was chosen to show both overall performance and how errors differ across imbalanced classes.

Pipelines and tuning
The first pipeline combined numeric and categorical preprocessing with class-weighted Logistic Regression. Numeric values were median-imputed and standardized; categorical values were imputed with their most frequent training-fold value and one-hot encoded. One-hot encoding avoids imposing an artificial order on nominal categories. class_weight="balanced" increases the influence of less frequent classes. All preprocessing was placed inside the pipeline so it was learned separately within each cross-validation fold.

The Logistic Regression baseline achieved mean five-fold CV macro F1 of 0.3826 (standard deviation 0.0131), balanced accuracy of 0.4675 (0.0103), and accuracy of 0.4716 (0.0034). A grid search tested C values of 0.01, 0.1, 1, and 10 using macro F1. C=1 ranked first, with macro F1 of 0.3826. The candidate results were close, so this search did not demonstrate a material improvement over the baseline.

The second pipeline used a Random Forest. Numeric values were median-imputed without scaling, while categorical values were imputed and one-hot encoded. The classifier used 50 trees, a maximum depth of 20, a minimum leaf size of five, and class_weight="balanced_subsample". The initial forest achieved CV macro F1 of 0.3842 (standard deviation 0.0152), balanced accuracy of 0.4530 (0.0093), and accuracy of 0.4742 (0.0015).

A small grid search compared three combinations of tree depth and minimum leaf size. The best setting was max_depth=20 and min_samples_leaf=5, the same as the initial configuration, with macro F1 of 0.3842. The tested alternatives performed worse. The two pipelines use different learning algorithms and numeric-feature handling, while sharing one-hot encoding for categorical data because both models need a suitable representation of nominal variables.

Held-out test results and discussion
On the untouched test set, Logistic Regression achieved macro F1 of 0.3764, balanced accuracy of 0.4580, and accuracy of 0.4680. The Random Forest achieved macro F1 of 0.3786, balanced accuracy of 0.4519, and accuracy of 0.4707. The forest had slightly higher macro F1 and accuracy, while Logistic Regression had higher balanced accuracy. These differences are small and do not establish a clear winner across all metrics.

Per-class results show that both models perform best on Fatal_Injury among the injury classes, although neither identifies every fatal case. Logistic Regression’s fatal-class precision and recall were 0.798 and 0.586; the forest’s were 0.764 and 0.621. Logistic Regression had higher F1 for Incapaciting_Injury (0.301 versus 0.281), No_Injury (0.496 versus 0.482), and Possible_Injury (0.263 versus 0.251). The forest had a slightly higher F1 for Nonincapaciting_Evident_Injury (0.266 versus 0.265) and Unknown (0.307 versus 0.258). The test set contained only 186 Unknown cases; both models’ high recall for this class came with low precision, so those results should be treated cautiously.

The majority class makes up approximately 41.4% of the test set. The models’ accuracy of about 46.8–47.1% is roughly 5.4–5.7 percentage points higher, but this is a modest improvement and should be considered alongside macro F1 and balanced accuracy. The CV and test results are also similar in scale, without an obvious large drop on the held-out data.

Limitations and conclusion
The results indicate that the selected recorded features provide some predictive signal, but classification across all six categories remains difficult. Class imbalance, overlap among injury categories, and the small Unknown class limit interpretation. Exact duplicate grouping prevents identical full rows crossing the split, but it does not guarantee that related people or records from the same incident are separated; incident identifiers were unavailable for such grouping. The random split also does not test performance on future years or unseen states. Numeric special codes and the timing of all remaining features should be checked against the FARS documentation.

Overall, neither pipeline is consistently superior. The Random Forest is marginally higher on test macro F1 and accuracy, while Logistic Regression is higher on balanced accuracy and performs better on several classes. The evidence supports reporting a close comparison rather than claiming a decisive winner. The tuning searches were deliberately limited in size for computational practicality, so broader hyperparameter and preprocessing comparisons could be explored if the project timeline allows.

Important rubric check: the brief asks for two pipelines that differ in most parts. These pipelines differ in model family, numeric scaling, and class-weighting strategy, but share categorical imputation and one-hot encoding. Be transparent about this. If the requirement is interpreted strictly, the existing experiments may not demonstrate broad differences in preprocessing or feature selection; don’t claim that they do.