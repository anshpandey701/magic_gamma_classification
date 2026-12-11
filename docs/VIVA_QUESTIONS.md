# MAGIC Gamma Telescope — Viva Questions

1. **Aim?** Classify telescope events as gamma signal or hadronic background.
2. **What is MAGIC?** Major Atmospheric Gamma Imaging Cherenkov telescopes.
3. **Problem type?** Supervised binary classification.
4. **What is a feature?** An input variable used for prediction.
5. **What is the target?** g for gamma and h for hadron.
6. **Number of features?** Ten.
7. **Number of records?** 19,020.
8. **What is supervised learning?** Learning from labelled examples.
9. **Why split data?** To test performance on unseen records.
10. **Why stratify?** Preserve class proportions in each split.
11. **What is cross-validation?** Repeated train/validation evaluation across folds.
12. **What is KNN?** Predicts using nearby labelled examples.
13. **What is Naive Bayes?** A probabilistic classifier based on Bayes theorem.
14. **What is Logistic Regression?** A classifier that estimates class probability.
15. **What is SVM?** Finds a separating boundary with a large margin.
16. **What is an RBF kernel?** A kernel for nonlinear decision boundaries.
17. **What is Random Forest?** An ensemble of decision trees.
18. **What is ANN/MLP?** A neural network with connected layers of neurons.
19. **Why scale features?** Some models are sensitive to feature ranges.
20. **Why use a pipeline?** Keep preprocessing inside cross-validation and avoid leakage.
21. **What is data leakage?** Training uses information that should be unavailable.
22. **What is accuracy?** Correct predictions divided by total predictions.
23. **What is precision?** Correct positive predictions divided by predicted positives.
24. **What is recall?** Detected positives divided by actual positives.
25. **What is F1?** Harmonic mean of precision and recall.
26. **What is a confusion matrix?** Counts correct and incorrect predictions by class.
27. **What is ROC-AUC?** Measures class ranking quality over thresholds.
28. **Why not accuracy alone?** It can hide poor minority-class performance.
29. **What is a baseline?** A simple reference model.
30. **Why set random_state?** Improve reproducibility.
31. **What is overfitting?** Learning training noise and generalizing poorly.
32. **What is underfitting?** Model is too simple to learn useful patterns.
33. **Why keep test data separate?** Avoid optimistic results from repeated tuning.
34. **What is joblib?** A library used to save and load Python models.
35. **How improve this project?** Tune hyperparameters, analyze features and validate on new data.
