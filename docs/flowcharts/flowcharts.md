# Project flowcharts

[Open all 38 diagrams as a PDF](Flowcharts.pdf) · [Source files](../../src/README.md)

I organized the diagrams by project phase and Python file. [Chart data](charts.json) · [Drawing code](draw.py)

## Project

1. [My five project phases](flow_project.png)

## Phase 1

2. [My notebook setup](flow_setup.png)

3. [My labeled dataset](flow_phase1.png)

4. [How I kept each paper in one split](flow_split.png)

5. [The four records I excluded](flow_valid.png)

## Phase 2

6. [My Arabic text versions](flow_phase2.png)

7. [Writing patterns in the training set](flow_eda.png)

## Phase 3

8. [Why I chose CAMeL BERT](flow_tools.png)

9. [My five writing-style features](flow_phase3.png)

10. [How I calculated F92](flow_valence.png)

11. [My saved model inputs](flow_representations.png)

12. [My TF-IDF calculation](flow_tfidf.png)

13. [One vector per abstract](flow_bert.png)

## Phase 4

14. [Training and saved results](flow_phase4.png)

15. [My logistic regression calculation](flow_logistic.png)

16. [How I chose the settings](flow_tuning.png)

17. [When I stopped training](flow_network.png)

18. [What my five features added](flow_ablation.png)

19. [My 24 test errors](flow_errors.png)

20. [My extra checks](flow_checks.png)

## Phase 5

21. [How I compared the four approaches](flow_phase5.png)

22. [My bootstrap intervals](flow_intervals.png)

23. [AraBERT and the TF-IDF SVM](flow_paired.png)

24. [How I checked feature effects](flow_interpret.png)

## Source

25. [__init__.py](src___init__.png) — How I imported the project

26. [pipeline.py](src_pipeline.png) — My project pipeline

27. [data_preparation.py](src_data_preparation.png) — From papers to model inputs

28. [compare_tags.py](src_compare_tags.png) — My tagger comparison

29. [camel_counts.py](src_camel_counts.png) — My CAMeL counts

30. [morphology_check.py](src_morphology_check.png) — My word-level tagging check

31. [modeling.py](src_modeling.png) — How I trained the classifiers

32. [learning_curves.py](src_learning_curves.png) — How I reconstructed loss curves

33. [plot_diagnostics.py](src_plot_diagnostics.png) — My model diagnostics

34. [decision_plots.py](src_decision_plots.png) — My PCA and decision-boundary plots

35. [review.py](src_review.png) — My checks on saved results

36. [utils.py](src_utils.png) — How I handled the files

37. [verify_results.py](src_verify_results.png) — How I verified the experiment

38. [visualization.py](src_visualization.png) — My figures by phase
