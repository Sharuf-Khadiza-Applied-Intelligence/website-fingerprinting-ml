# Results

`reported_model_performance.csv` transcribes rounded values from the supplied
written report. The dataset and original result outputs were unavailable, so
these values are historical, not independently reproduced. Some experiments
used different splits and configurations. The report's 2,954/3,957 correct
predictions round to 74.7%; the source code's final comment instead says 74.6%.

The refactored pipeline writes its own metrics and run metadata under
`outputs/results/`. It is not an exact reproducer of the historical splits.
