# Source code guide

I used [pipeline.py](pipeline.py) to run the five phases and [review.py](review.py) to check the saved results.

- [__init__.py](__init__.py): How I imported the project
- [pipeline.py](pipeline.py): My project pipeline
- [data_preparation.py](data_preparation.py): From papers to model inputs
- [compare_tags.py](compare_tags.py): My tagger comparison
- [camel_counts.py](camel_counts.py): My CAMeL counts
- [morphology_check.py](morphology_check.py): My word-level tagging check
- [modeling.py](modeling.py): How I trained the classifiers
- [learning_curves.py](learning_curves.py): How I reconstructed loss curves
- [plot_diagnostics.py](plot_diagnostics.py): My model diagnostics
- [decision_plots.py](decision_plots.py): My PCA and decision-boundary plots
- [review.py](review.py): My checks on saved results
- [utils.py](utils.py): How I handled the files
- [verify_results.py](verify_results.py): How I verified the experiment
- [visualization.py](visualization.py): My figures by phase
