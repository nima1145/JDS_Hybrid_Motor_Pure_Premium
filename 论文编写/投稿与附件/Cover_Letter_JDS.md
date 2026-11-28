# Cover Letter — *Journal of Data Science*

**Date**: November 28, 2026  
**To**: Editorial Board, *Journal of Data Science*  
**Section**: Data Science in Action / Statistical Data Science  
**Manuscript Title**: *Where Do Machine Learning Gains Originate in Motor Insurance Ratemaking? Cross-Country Evidence from Frequency–Severity Hybrid Modeling and Symmetric SHAP Actuarial Prior Diagnostics*

Dear Editors,

Please find enclosed my original research manuscript for consideration in *Journal of Data Science* under the *Data Science in Action* / *Statistical Data Science* section.

In motor third-party liability (MTPL) ratemaking, practitioners face a persistent trade-off between classical generalized linear models (GLMs)—which guarantee portfolio-level balance and transparent multiplicative risk factors—and gradient boosted decision trees (GBDTs), which improve predictive deviance yet frequently drift in calibration under heavy-tailed claims. Evaluating up to eleven ratemaking paradigms across 841,203 policies from two contrasting European portfolios—France (`freMTPL2`, 677,991 policies; 3.68% positive claims) and Belgium (`beMTPL97`, 163,212 policies; 11.20% positive claims)—under identical stratified cross-validation, equal-budget Optuna tuning, and 1,000-replicate Poisson bootstrap inference, this study establishes three main findings:

1. **Frequency-side dominance of machine learning gains**: In France, replacing only the frequency component with LightGBM accounts for 79.6% ($-2.8865$ of $-3.6245$) of the total Tweedie deviance reduction from two-stage GLM to two-stage LightGBM. In Belgium, replacing severity with LightGBM degrades out-of-fold accuracy and balance, making the hybrid architecture (**Hybrid B**: LightGBM frequency $\times$ Gamma GLM severity) the top-performing model overall (Tweedie deviance 77.5880, Gini 0.2518; $p=0.002$ vs. two-stage GLM and $p<0.001$ vs. end-to-end XGBoost/LightGBM).
2. **Symmetric cross-country stress-testing with balance post-calibration and monotonicity**: Leakage-free out-of-fold balance scaling restores aggregate loss ratios ($1.0001$--$1.0021$) but fails to repair decile calibration slope distortions in France ($1.339$--$1.391$) and leaves end-to-end XGBoost significantly worse than Hybrid B in Belgium ($p<0.001$). Enforcing explicit monotonicity constraints on Hybrid B incurs negligible deviance loss ($p=0.056$ in France; $p=0.254$ in Belgium) while tightening calibration slope to 1.0634 (France) and 1.0035 (Belgium).
3. **Auditable prior alignment**: A symmetric SHAP screening diagnostic ($\text{CAR}_{\text{sig}}$) confirms 100% directional agreement with statistically significant non-spatial GLM priors on frequency in both countries while flagging heavy-tail noise overfitting on severity.

This work aligns directly with *Journal of Data Science*'s mission by integrating rigorous statistical inference, large-scale real-world actuarial portfolios, interpretable machine learning, and a fully reproducible open-source pipeline (`https://github.com/nima1145/JDS_Hybrid_Motor_Pure_Premium`).

I confirm that this manuscript is original, has not been published previously, and is not under consideration elsewhere. All datasets are publicly available, all replication scripts and raw output tables are openly archived, and there are no competing interests to declare.

Sincerely,  
**Jiachen Zhang**  
Guangzhou University, Guangzhou, China  
Email: 1378896873@qq.com
