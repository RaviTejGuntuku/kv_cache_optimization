# Matched GPU performance pilot

120 measured requests; all valid: True; trajectory mismatches: 0.

| Task | Regime | Version | n | Mean (s) | Median (s) | Std dev (s) | CV |
|---|---|---|---:|---:|---:|---:|---:|
| B-sp_266_Normalized | compile_included | control | 5 | 10.6136 | 10.4409 | 1.2885 | 12.1% |
| B-sp_266_Normalized | compile_included | optimized | 5 | 11.7057 | 11.7635 | 0.5468 | 4.7% |
| B-sp_266_Normalized | precompiled | control | 5 | 7.5901 | 7.3783 | 0.5581 | 7.4% |
| B-sp_266_Normalized | precompiled | optimized | 5 | 6.4946 | 6.4153 | 0.2913 | 4.5% |
| M-eval-042 | compile_included | control | 5 | 9.3611 | 9.2447 | 0.7290 | 7.8% |
| M-eval-042 | compile_included | optimized | 5 | 9.4212 | 9.4147 | 0.3838 | 4.1% |
| M-eval-042 | precompiled | control | 5 | 5.4395 | 5.2878 | 0.2852 | 5.2% |
| M-eval-042 | precompiled | optimized | 5 | 2.9001 | 2.8552 | 0.1185 | 4.1% |
| M-eval-052 | compile_included | control | 5 | 31.0922 | 30.5007 | 4.1261 | 13.3% |
| M-eval-052 | compile_included | optimized | 5 | 29.9876 | 28.7906 | 1.9107 | 6.4% |
| M-eval-052 | precompiled | control | 5 | 7.7519 | 7.5104 | 0.4789 | 6.2% |
| M-eval-052 | precompiled | optimized | 5 | 5.0587 | 5.0028 | 0.1631 | 3.2% |
| M-eval-140 | compile_included | control | 5 | 18.9308 | 18.1074 | 1.5824 | 8.4% |
| M-eval-140 | compile_included | optimized | 5 | 18.0281 | 18.0266 | 0.6444 | 3.6% |
| M-eval-140 | precompiled | control | 5 | 15.2590 | 14.9906 | 1.2849 | 8.4% |
| M-eval-140 | precompiled | optimized | 5 | 12.6934 | 12.5697 | 0.4454 | 3.5% |
| M-eval-277 | compile_included | control | 5 | 8.9527 | 8.8062 | 0.4948 | 5.5% |
| M-eval-277 | compile_included | optimized | 5 | 10.7600 | 10.8129 | 0.4444 | 4.1% |
| M-eval-277 | precompiled | control | 5 | 4.0014 | 3.9245 | 0.2828 | 7.1% |
| M-eval-277 | precompiled | optimized | 5 | 3.3683 | 3.3627 | 0.1100 | 3.3% |
| M-eval-283 | compile_included | control | 5 | 8.4783 | 8.3233 | 0.6523 | 7.7% |
| M-eval-283 | compile_included | optimized | 5 | 10.2932 | 10.2646 | 0.2997 | 2.9% |
| M-eval-283 | precompiled | control | 5 | 3.8247 | 3.7285 | 0.2555 | 6.7% |
| M-eval-283 | precompiled | optimized | 5 | 3.2495 | 3.2734 | 0.0495 | 1.5% |

Median task-level precompiled speedup: 1.1798×; paired task bootstrap 95% interval: [1.1445721886928792, 1.6766191448745373].
Performance gate for full rerun: False. Tasks requiring ten observations: ['B-sp_266_Normalized', 'M-eval-052'].

Both endpoints include final validation. Compile-included requests disable the compiler cache. Precompiled requests begin with a prepared schema and fresh document KV. Model load, unscored warm-ups, reference scoring and measurement-record serialization are outside the timer.

All observations are retained. Timing repetitions are not independent semantic trials. The subset was selected by admission and task-ID order, not observed speedup. Original 960-cell results are unchanged.
