# Industrial Intelligence
# Bearing Fault Classification — Model Evaluation Report

**Project:** AI-Powered Predictive Maintenance Platform for Industrial Motors  
**Evaluation scope:** Bearing condition classification  
**Status:** Experimental research results  
**Last updated:** December 2026

---

## 1. Executive Summary

This report consolidates the initial machine-learning experiments conducted
using the Case Western Reserve University (CWRU) and Paderborn bearing
datasets.

The objective is to investigate whether vibration-based features can
distinguish healthy bearings from different bearing fault conditions, and
whether models can generalize across recordings, operating loads, physical
specimens, and datasets.

The experiments show promising within-dataset classification performance.
However, cross-dataset evaluation reveals substantial distribution shift,
and specimen-independent evaluation demonstrates that raw-feature
performance can depend strongly on the physical specimens used for training.

An RMS-normalized experiment improved the observed specimen-holdout results,
but it uses information from the complete test recording. It is therefore
an offline, transductive experiment rather than a validated real-time
streaming solution.

These results establish a useful research baseline. They do not yet
demonstrate reliable industrial deployment or generalization to arbitrary
motors and bearings.

## 2. Scope and Classification Objective

The initial machine-learning task is bearing condition classification
using vibration signals.

The project currently investigates these conditions:

- Normal bearing condition
- Inner-race fault
- Ball fault
- Outer-race fault
- Mixed bearing damage, where supported by the dataset

This is a bearing-focused condition-monitoring task. It should not be
described as a complete solution for every possible industrial motor
failure.

The initial objective is to identify patterns associated with bearing
conditions. Later project stages may incorporate additional sensor
measurements, historical maintenance records, simulated streaming data,
and a grounded maintenance-assistance system.

## 3. Datasets

### 3.1 CWRU

The initial CWRU subset contains 16 recordings:

- 4 normal recordings
- 4 inner-race fault recordings
- 4 ball fault recordings
- 4 outer-race fault recordings

The selected signals are drive-end vibration recordings sampled at
12 kHz.

The feature extraction pipeline uses windows of 2,048 samples with
50% overlap.

### 3.2 Paderborn

Two Paderborn feature datasets have been evaluated.

The original three-specimen experiment contains 60 recordings and
2,605 accepted windows.

The expanded six-specimen experiment contains:

- 6 physical bearing specimens
- 20 recordings per specimen
- 120 recordings
- 5,257 accepted windows
- 11 numerical features

The six specimens are:

| Specimen | Condition |
|---|---|
| K001 | Normal |
| K002 | Normal |
| KA04 | Outer-race fatigue pitting |
| KA15 | Outer-race plastic deformation |
| KI04 | Inner-race fatigue pitting |
| KI14 | Mixed damage |

KI14 has both inner-ring fatigue pitting and outer-ring plastic
deformation. It should not be treated as a pure inner-race fault.

All six specimens in the expanded experiment have the nominal
operating-condition identifier `N15_M07_F10`.

The expanded dataset contains four classification groups:
Normal, inner-race fault, outer-race fault, and mixed damage.

### 3.3 Paderborn data-quality processing

The expanded extraction pipeline evaluates timestamp intervals and
rejects windows that violate the configured timestamp-quality policy.

The extraction summary is:

| Measurement | Result |
|---|---:|
| Candidate windows | 5,420 |
| Accepted windows | 5,257 |
| Rejected windows | 163 |
| Recordings | 120 |
| Physical specimens | 6 |

Accepted windows are interpolated onto a uniform time grid before
feature extraction.

The original raw MAT files and the original three-specimen feature
outputs were retained.

## 4. Feature Engineering

The experiments use time-domain and frequency-domain characteristics
derived from vibration signals.

The feature groups include:

### 4.1 Time-domain features

- Mean
- Standard deviation
- Root mean square (RMS)
- Peak-to-peak amplitude
- Absolute peak
- Skewness
- Kurtosis
- Crest factor

### 4.2 Spectral features

- Dominant frequency
- Spectral centroid
- Spectral entropy

The common-band CWRU/Paderborn comparison also evaluates spectral
features within a shared frequency range of 0–6 kHz.

The Paderborn native vibration sampling rate is approximately 64 kHz.
The common-band comparison preserves its native signal rather than
assuming that its acquisition environment is identical to CWRU.

## 5. CWRU Within-Dataset Evaluation

The CWRU evaluation uses grouped cross-validation.

`StratifiedGroupKFold` separates recordings between training and testing
folds. This avoids placing windows from the same recording in both
training and testing partitions.

The experiment compares time-domain, spectral, and combined features.

| Feature group | Window accuracy | Recording accuracy |
|---|---:|---:|
| Time-domain | 100% | 100% |
| Spectral | 99.09% | 100% |
| Combined | 100% | 100% |

The experiment covers 3,065 windows from 16 recordings across four
classes.

**Interpretation:** The selected CWRU recordings are highly separable
under this grouped recording-level evaluation.

**Limitation:** There are only four recordings per class. This does not
establish generalization to other bearing installations, sensors,
machines, or acquisition environments.

## 6. CWRU Load-Independent Evaluation

A leave-one-load-out experiment evaluates whether classification
performance is retained when an operating load is excluded from training.

The experiment compares full 11-feature and reduced 10-feature
configurations.

| Configuration | Mean accuracy | Mean macro F1 | Mean balanced accuracy |
|---|---:|---:|---:|
| Full 11 features | 100% | 100% | 100% |
| Reduced 10 features | 100% | 100% | 100% |

The saved recording-level metrics also show 100% accuracy for the
evaluated held-out recordings.

**Interpretation:** The selected CWRU recordings remained separable
under the tested held-out-load procedure.

**Limitation:** This result applies to the available CWRU recordings
and tested load conditions. It is not evidence of generalization to
arbitrary industrial operating conditions.

## 7. Original Paderborn Three-Specimen Evaluation

The original Paderborn experiment contains 2,605 windows from
60 recordings.

Recording-grouped cross-validation was used. Windows from a recording
were not distributed across training and testing folds.

The saved evaluation results show:

- Time-domain window accuracy: 100%
- Spectral window accuracy: 99.92%
- Combined window accuracy: 100%
- Recording-level accuracy: 100% for the evaluated feature groups

**Important distinction:** The original experiment contains one
physical specimen per class. Different recordings of the same physical
specimen can appear in different folds.

This is recording-independent validation, not specimen-independent
validation.

## 8. Expanded Paderborn Six-Specimen Recording-Independent Evaluation

The expanded experiment evaluates five condition classes using
120 recordings from six physical specimens.

The evaluation uses four grouped folds, with recording IDs used as
the grouping variable.

The Random Forest configuration uses:

- 300 trees
- Balanced class weights
- Random state 42
- 11 time-domain and spectral features
- Equal total training weight per recording

Probabilities are aggregated at recording level.

### Results

| Metric | Window level | Recording level |
|---|---:|---:|
| Accuracy | 99.56% | 100% |
| Macro F1 | 99.51% | 100% |
| Balanced accuracy | 99.57% | 100% |

All 120 recordings were correctly classified at recording level.

**Interpretation:** The model distinguishes the evaluated condition
classes very effectively across held-out recordings.

**Limitation:** Physical specimens are shared across training and
testing through their separate recordings. Consequently, this
experiment does not test classification of entirely unseen bearings.

## 9. Cross-Dataset Evaluation: CWRU to Paderborn

A cross-dataset experiment trains on CWRU and tests on Paderborn.

Only the three shared classes are included:

- Normal
- Inner-race fault
- Outer-race fault

The CWRU ball-fault class is excluded because there is no corresponding
class in this three-class evaluation.

| Configuration | Recording accuracy | Recording macro F1 | Recording balanced accuracy |
|---|---:|---:|---:|
| Full 11 features | 66.67% | 55.56% | 66.67% |
| Reduced 10 features | 33.33% | 16.67% | 33.33% |

The full-feature experiment uses 2,596 training windows from
12 CWRU recordings and tests on 2,605 Paderborn windows from
60 recordings.

The full-feature model classified all normal Paderborn recordings as
outer-race faults, while the inner-race and outer-race recordings
were classified correctly at recording level.

The spectral-only configuration also performed poorly in the
cross-dataset experiment.

### Interpretation

Strong within-dataset results do not automatically transfer between
datasets.

Possible contributors include differences in:

- Sensor mounting and measurement chains
- Signal scaling and calibration
- Acquisition systems
- Bearing characteristics
- Operating conditions
- Frequency-domain distributions

The current experiments do not isolate one specific cause.

**Research implication:** Cross-dataset generalization must be treated
as a separate research problem rather than inferred from within-dataset
accuracy.

## 10. Paderborn Specimen-Independent Binary Evaluation

This experiment investigates a harder question:

Can a model trained on two physical specimens classify recordings
from two different physical specimens?

The experiment is restricted to two classes:

- Normal
- Outer-race fault

There are two physical specimens per class:

| Class | Specimens |
|---|---|
| Normal | K001, K002 |
| Outer-race fault | KA04, KA15 |

Two directional holdout experiments are conducted.

### 10.1 Raw-feature baseline

The first direction trains on K001 and KA04, then tests on K002
and KA15.

The second direction trains on K002 and KA15, then tests on K001
and KA04.

Combined recording-level results:

| Metric | Result |
|---|---:|
| Accuracy | 75% |
| Macro F1 | 73.33% |
| Balanced accuracy | 75% |
| Recordings | 80 |

The second direction fails to identify the KA04 outer-race recordings.
All 20 KA04 recordings are classified as normal.

The raw amplitude-only experiment also performs poorly: it predicts
all held-out recordings as normal in both directions.

### 10.2 RMS-normalized experiment

A separate experiment divides five amplitude-dependent features by
the median window RMS of each complete recording:

- Mean
- Standard deviation
- RMS
- Peak-to-peak amplitude
- Absolute peak

Six other features are retained:

- Skewness
- Kurtosis
- Crest factor
- Dominant frequency
- Spectral centroid
- Spectral entropy

The same two specimen-holdout directions are used.

| Metric | Result |
|---|---:|
| Accuracy | 100% |
| Macro F1 | 100% |
| Balanced accuracy | 100% |
| Recordings | 80 |

All 80 recordings are correctly classified in the combined evaluation.

### 10.3 Interpretation and limitations

The improvement suggests that relative waveform characteristics
may transfer better than raw amplitude values in this particular
four-specimen experiment.

However, the normalization reference is calculated using the
complete recording, including the held-out test recording.

This is label-free, offline, transductive normalization. It is not
equivalent to a real-time system that must classify an incoming
signal without access to the complete recording.

Only four physical specimens are represented, with two specimens
per class. The result must not be interpreted as proof of broad
unseen-bearing generalization.

The Random Forest probability outputs are vote proportions, not
calibrated failure probabilities.

## 11. Feature Ablation Experiments

Feature ablation investigates whether model performance depends
on particular feature groups.

### 11.1 RMS-normalized feature groups

Four configurations were tested:

1. All 11 normalized/retained features
2. Amplitude-only features
3. Shape/spectral-only features
4. Normalized amplitude without standard deviation and RMS

All four configurations achieved:

- 100% recording accuracy
- 100% macro F1
- 100% balanced accuracy

in both specimen-holdout directions.

### 11.2 Targeted feature removal

Six configurations were tested:

1. All normalized features
2. Without mean
3. Without peak features
4. Without skewness and kurtosis
5. Without spectral features
6. Shape/spectral-only

All six configurations achieved 100% recording accuracy,
macro F1, and balanced accuracy in both directions.

### 11.3 Interpretation

Multiple feature subsets independently distinguish the four
physical specimens in this experiment.

This does not establish that any particular feature is universally
unnecessary.

The small number of physical specimens and the complete-recording
normalization procedure limit the conclusions.

## 12. Model-Family Comparison

Four model families were evaluated using the same two specimen-holdout
directions and the same RMS-normalized feature representation.

| Model | Mean accuracy | Mean macro F1 | Mean balanced accuracy |
|---|---:|---:|---:|
| Random Forest | 100% | 100% | 100% |
| Extra Trees | 100% | 100% | 100% |
| Logistic Regression | 100% | 100% | 100% |
| HistGradientBoosting | 50% | 50% | 50% |

Random Forest, Extra Trees, and Logistic Regression classified
all held-out recordings correctly in both directions.

HistGradientBoosting succeeded in one direction and completely
reversed the predictions in the other direction.

The probability diagnostic showed that the incorrect predictions
in the failing direction were confident model outputs rather than
merely borderline decisions.

### Interpretation

There is no evidence from this experiment that Random Forest is
more accurate than Extra Trees or Logistic Regression.

Random Forest is retained as the primary baseline for continuity
with earlier experiments. Logistic Regression provides a useful
simpler comparison, while Extra Trees is another strong alternative.

HistGradientBoosting's directional failure should be documented
rather than hidden by reporting only its successful direction.

## 13. Summary of Evaluation Evidence

| Evaluation | Main result | What it tests |
|---|---|---|
| CWRU grouped recording CV | 100% recording accuracy | Unseen recordings |
| CWRU leave-one-load-out | 100% mean accuracy | Tested held-out loads |
| Original Paderborn grouped recording CV | 100% recording accuracy | Unseen recordings, known specimens |
| Expanded Paderborn grouped recording CV | 100% recording accuracy | Unseen recordings, known specimens |
| CWRU to Paderborn | 66.67% full-feature recording accuracy | Cross-dataset transfer |
| Paderborn raw specimen holdout | 75% combined recording accuracy | Unseen specimens in binary task |
| Paderborn RMS-normalized specimen holdout | 100% combined recording accuracy | Unseen specimens with offline normalization |
| Model-family comparison | 3 models at 100%; HGB at 50% | Model behavior in two holdout directions |
| Feature ablation | All tested configurations at 100% | Feature-subset behavior on four specimens |

These results are not directly interchangeable because the datasets,
classes, validation procedures, and feature representations differ.

## 14. Key Limitations

The following limitations must remain visible in any presentation
of the results.

### 14.1 Limited physical specimen diversity

A large number of windows or recordings does not imply an equally
large number of independent physical bearings.

The binary specimen-holdout experiments contain only four physical
specimens.

### 14.2 Offline normalization

The RMS-normalized specimen-holdout experiments use the complete
test recording to calculate its normalization reference.

A future streaming evaluation must use a causal procedure that
does not depend on future samples.

### 14.3 Cross-dataset distribution shift

The CWRU-to-Paderborn results show that high within-dataset
accuracy does not guarantee cross-dataset transfer.

### 14.4 Sensor and acquisition differences

Differences in measurement systems, sensor installation, signal
scaling, and operating conditions may influence extracted features.

The current experiments do not identify a single causal explanation.

### 14.5 Probability interpretation

Classifier probabilities have not been calibrated.

They must not be presented as the probability that a bearing will
fail within a particular period.

### 14.6 Deployment evidence

The experiments do not yet demonstrate:

- Reliable performance on arbitrary industrial motors
- Generalization across a large population of unseen bearings
- Real-time streaming performance
- Calibrated risk estimates
- Maintenance decision accuracy
- Safe automated machinery control

## 15. Recommended Next Research Steps

The following sequence is recommended.

1. **Expand specimen-independent validation.**
   Investigate KI04 and KI14 and design additional holdout experiments
   that test physical specimens not used for training.

2. **Develop streaming-compatible normalization.**
   Compare complete-recording normalization with causal running
   statistics or calibration using an initial reference segment.

3. **Investigate cross-dataset adaptation.**
   Examine feature distributions and evaluate normalization or
   adaptation methods without leaking test labels.

4. **Evaluate additional datasets.**
   Introduce NASA IMS data as a separate external evaluation source
   after its signal characteristics and label definitions are reviewed.

5. **Assess robustness.**
   Test sensitivity to noise, operating conditions, signal quality,
   and changes in sensor measurements.

6. **Calibrate model outputs.**
   Only after obtaining sufficiently representative validation data,
   investigate probability calibration and decision thresholds.

7. **Integrate the validated model into the application.**
   Preserve model versioning, prediction traceability, input
   validation, and clear limitations in the user interface.

## 16. Research Conclusion

The initial CWRU and Paderborn experiments demonstrate that
vibration-based bearing classification can achieve very high
recording-level performance under selected within-dataset
validation procedures.

However, cross-dataset evaluation and raw-feature specimen
holdout experiments reveal important generalization challenges.

RMS-normalized features substantially improve the observed
four-specimen binary holdout results, and several model families
and feature subsets perform well under that experimental setup.

These findings justify further investigation of relative waveform
features, specimen diversity, and streaming-compatible preprocessing.

The current results should be considered experimental evidence,
not proof of general industrial reliability.

The next priority is broader physical-specimen validation and
causal, streaming-compatible preprocessing before presenting
the classifier as deployment-ready.

---

## 17. Reproducibility: Main Evaluation Artifacts

The following scripts and result directories contain the current
evaluation artifacts.

### CWRU and original Paderborn

- `data/metadata/model_evaluation/evaluate_cwru_feature_groups.py`
- `data/metadata/model_evaluation/evaluate_paderborn_feature_groups.py`
- `data/metadata/model_evaluation/leave_one_load_out.py`

### Expanded Paderborn

- `data/metadata/paderborn/extract_six_specimens_features.py`
- `data/metadata/model_evaluation/evaluate_paderborn_six_specimen_recording_cv.py`
- `data/metadata/model_evaluation/six_specimen_recording_cv/`


### Four-Class Recording-Grouped Cross-Validation

**Objective**

Evaluate four-class bearing-condition classification using recordings
from six Paderborn bearing specimens.

**Experimental setup**

- Dataset: six-specimen Paderborn feature dataset.
- Specimens: K001, K002, KA04, KA15, KI04, KI14.
- Conditions: Normal, Inner-race fault, Outer-race fault, Mixed damage.
- Recordings: 120.
- Feature windows: 5,257.
- Input features: 11 vibration features.
- Model: RandomForestClassifier with 300 trees.
- Evaluation: four-fold StratifiedGroupKFold.
- Grouping variable: recording_id.
- Training sample weighting: equal total weight per recording.
- Primary evaluation unit: complete recording, using mean window
  classification probabilities.

**Results**

| Metric | Result |
|---|---:|
| Recording accuracy | 100.00% |
| Recording macro-F1 | 100.00% |
| Recording balanced accuracy | 100.00% |
| Window accuracy | 99.56% |
| Window macro-F1 | 99.51% |
| Window balanced accuracy | 99.57% |

All 120 recordings were correctly classified in the saved
cross-validation predictions.

**Important methodological limitation**

The grouping prevents windows from the same recording appearing
in both training and testing sets. However, it does not separate
physical bearing specimens.

All six specimens appear in both training and testing in every
fold. Consequently, this experiment evaluates unseen recordings
from represented specimens, not generalization to previously unseen
physical specimens.

Furthermore, Inner-race fault is represented by only KI04, and
Mixed damage is represented by only KI14. The experiment therefore
cannot establish generalization of those two conditions to other
physical specimens.

These results are evidence of strong within-dataset recording-level
classification performance under this particular evaluation setup.
They do not establish broad industrial reliability or unseen-specimen
generalization.

**Reproducibility artifacts**

- `data/metadata/model_evaluation/evaluate_paderborn_six_specimen_recording_cv.py`
- `data/metadata/model_evaluation/six_specimen_recording_cv/metrics.csv`
- `data/metadata/model_evaluation/six_specimen_recording_cv/fold_summary.csv`
- `data/metadata/model_evaluation/six_specimen_recording_cv/recording_predictions.csv`
- `data/metadata/model_evaluation/six_specimen_recording_cv/recording_confusion_matrix.csv`


### Cross-dataset evaluation

- `data/metadata/model_evaluation/cross_dataset_validation.py`
- `data/metadata/model_evaluation/audit_cross_dataset_feature_distributions.py`
- `data/metadata/model_evaluation/cross_dataset_metrics.csv`

### Specimen-independent evaluation

- `data/metadata/model_evaluation/evaluate_paderborn_specimen_holdout.py`
- `data/metadata/model_evaluation/evaluate_paderborn_specimen_holdout_rms_normalized.py`
- `data/metadata/model_evaluation/two_class_specimen_holdout/`
- `data/metadata/model_evaluation/two_class_specimen_holdout_rms_normalized/`

### Feature and model comparisons

- `data/metadata/model_evaluation/compare_paderborn_model_families.py`
- `data/metadata/model_evaluation/ablate_paderborn_rms_normalized_features.py`
- `data/metadata/model_evaluation/targeted_paderborn_feature_ablation.py`
- `data/metadata/model_evaluation/model_family_comparison/`
- `data/metadata/model_evaluation/rms_normalized_feature_ablation/`
- `data/metadata/model_evaluation/targeted_feature_ablation/`


## HistGradientBoosting Five-Band Spectral Ablation

### Objective

Investigate whether individual frequency bands influence the
specimen-holdout performance of HistGradientBoostingClassifier (HGB).

### Experimental setup

- Dataset: Paderborn four-specimen, two-class subset.
- Specimens: K001, K002, KA04, KA15.
- Recordings: 80.
- Accepted windows: 3,497.
- Evaluation: two directional specimen-holdout experiments.
- Evaluation unit: recording-level predictions obtained by aggregating
  window-level probabilities.
- Model: same HGB configuration and recording-level sample weighting
  used in the preceding spectral representation comparison.

### Results

| Configuration | Mean accuracy | Mean macro F1 |
|---|---:|---:|
| All five bands | 0.750 | 0.6667 |
| Without 0-2 kHz | 0.875 | 0.8667 |
| Without 2-4 kHz | 0.750 | 0.6667 |
| Without 4-7 kHz | 0.750 | 0.6667 |
| Without 7-10 kHz | 0.500 | 0.3333 |
| Without 10 kHz-Nyquist | 0.525 | 0.3845 |

### KA15 paired prediction analysis

In the K001 and KA04 training / K002 and KA15 testing direction:

- With all five bands, KA15 had 0/20 correct recording predictions.
- Without the 0-2 kHz band, KA15 had 10/20 correct predictions.
- Mean KA15 outer-race fault probability increased from 0.1980
  to 0.5291.
- All 20 recording probabilities shifted toward the outer-race fault
  class.
- Ten predictions crossed the 0.5 classification threshold.

### Interpretation

Removing the 0-2 kHz band improved the average performance of this
HGB experiment. The paired KA15 analysis showed that this improvement
was associated with a consistent shift in predicted fault probabilities,
although half of the KA15 recordings remained incorrectly classified.

Removing the 7-10 kHz or 10 kHz-to-Nyquist band substantially degraded
performance in the tested directions. These results suggest that the
frequency bands have unequal influence on this model.

### Limitations

- Only four specimens and two holdout directions were evaluated.
- Results may depend on the selected specimens and HGB decision boundaries.
- Leave-one-band-out experiments do not establish independent causal
  contributions or interactions between frequency bands.
- Spectral associations do not establish the physical cause of bearing
  damage.
- These results do not establish generalization to unseen industrial
  bearings or operating conditions.

### Decision

Retain the configuration without the 0-2 kHz band as an experimental
candidate for future validation. Do not designate it as the production
model based on this limited specimen set.

The HGB spectral-band diagnostic is considered complete for the
current four-specimen investigation.


## Production Two-Class Model: Unseen Inner-Race Challenge Audit

### Objective

The production inference pipeline supports only two classes:

- Normal
- Outer-race fault

KI04 and KI14 are inner-race fault specimens that were not included
in the four-specimen production training set. They were evaluated as
out-of-scope challenge specimens to examine how the two-class models
behave when presented with a fault category they cannot represent.

This is a challenge audit, not a valid inner-race classification
accuracy evaluation.

### Evaluation coverage

| Specimen | Actual condition | Accepted windows |
|---|---|---:|
| KI04 | Inner-race fault | 877 |
| KI14 | Inner-race fault | 883 |

The production models were evaluated without changing their trained
artifacts or inference pipeline.

### Window-level results

Percentage of accepted windows assigned to the supported
Outer-race fault class:

| Model | KI04 | KI14 |
|---|---:|---:|
| Random Forest | 88.83% | 100% |
| Extra Trees | 63.51% | 100% |
| Logistic Regression | 84.83% | 100% |
| HistGradientBoosting | 71.95% | 100% |

These percentages describe classifier outputs. They are not
inner-race detection accuracy or calibrated probabilities.

### Interpretation

All four models assigned every accepted KI14 window to the
Outer-race fault class. KI04 also produced predominantly
Outer-race fault predictions, although the degree of agreement
varied across model families.

The results demonstrate a significant limitation of the current
two-class design: an unsupported fault category is forced into one
of the two available classes. Agreement between models does not
make that classification physically correct.

The four models share the same underlying training specimens,
feature pipeline, and supported class definitions. Their agreement
must not be treated as four independent confirmations.

### Limitations

- KI04 and KI14 are challenge specimens, not supported target classes.
- The audit does not establish inner-race fault recognition.
- Training specimen results are in-sample and are not independent
  performance estimates.
- Window-level observations from one physical specimen are correlated
  and must not be treated as independent bearings.
- The model scores are not calibrated probabilities of physical
  damage or future failure.
- The audit does not establish generalization to arbitrary industrial
  bearings.

### Production decision

Retain the current model as a two-class research prototype only.
Do not present it as a general multi-class bearing fault classifier.

A future extension must explicitly support additional fault classes,
use appropriate training specimens, and undergo specimen-independent
validation before claiming inner-race fault recognition.

The current challenge audit does not change the production model
artifacts or deployed application.
