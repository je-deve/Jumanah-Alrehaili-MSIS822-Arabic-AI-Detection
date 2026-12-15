# Source code guide

[All flowcharts](../docs/flowcharts/flowcharts.md) · [PDF](../docs/flowcharts/Flowcharts.pdf)

I used [pipeline.py](pipeline.py) to run the five phases and [review.py](review.py) to check the saved results.

## [__init__.py](__init__.py)

![How I imported the project](../docs/flowcharts/src___init__.png)

## [pipeline.py](pipeline.py)

![My project pipeline](../docs/flowcharts/src_pipeline.png)

## [data_preparation.py](data_preparation.py)

![From papers to model inputs](../docs/flowcharts/src_data_preparation.png)

## [compare_tags.py](compare_tags.py)

![My tagger comparison](../docs/flowcharts/src_compare_tags.png)

## [camel_counts.py](camel_counts.py)

![My CAMeL counts](../docs/flowcharts/src_camel_counts.png)

## [morphology_check.py](morphology_check.py)

![My word-level tagging check](../docs/flowcharts/src_morphology_check.png)

## [modeling.py](modeling.py)

![How I trained the classifiers](../docs/flowcharts/src_modeling.png)

## [learning_curves.py](learning_curves.py)

![How I reconstructed loss curves](../docs/flowcharts/src_learning_curves.png)

## [plot_diagnostics.py](plot_diagnostics.py)

![My model diagnostics](../docs/flowcharts/src_plot_diagnostics.png)

## [decision_plots.py](decision_plots.py)

![My PCA and decision-boundary plots](../docs/flowcharts/src_decision_plots.png)

## [review.py](review.py)

![My checks on saved results](../docs/flowcharts/src_review.png)

## [utils.py](utils.py)

![How I handled the files](../docs/flowcharts/src_utils.png)

## [verify_results.py](verify_results.py)

![How I verified the experiment](../docs/flowcharts/src_verify_results.png)

## [visualization.py](visualization.py)

![My figures by phase](../docs/flowcharts/src_visualization.png)
