# README


# δ¹³C and δ¹⁵N Isotope Values Alone Are Insufficient Predictors For Burial Context: A Logistic Regression Analysis Of Caracol, Belize

## Abstract

Social inequality in ancient Maya cities like Caracol, Belize, is often
studied through stable carbon (13C) and nitrogen (15N) isotope analysis
of human bone collagen to detect differences in maize and protein
consumption. Using 84 monumental and residential burials from the CAMBIO
Humans database, this project tests whether a regularized logistic
regression classifier that has been validated via stratified 5-fold
cross-validation and 1,000 bootstraps can classify burial context from
isotopic signatures alone. While 15N acts as the primary predictor and
the model achieves 71%–74% balanced accuracy (surpassing the 50%
balanced baseline), it fails to exceed the 71.4% raw accuracy threshold.
Substantial isotopic overlap limits reliable single-burial
classification without larger datasets or additional proxies, though it
does reflect Caracol’s complex agricultural access and potential
post-mortem diagenesis.

## Introduction

The questions of community and complexity are considered some of the
grand challenges in archaeology (Kintigh et al., 2014). How do major
urban centers arise? And what are the ways in which we can uncover the
inequalities of such complex centers? One possible way to differentiate
food access across a city is through δ13C and δ15N isotope analysis on
bone collagen (White et al., 2001). This type of analysis could be very
helpful within the Maya area of Mesoamerica, as Maya cities have highly
stratified systems. Previous research has shown that there is a
difference in isotope values between elite individuals living within
palaces and those living outside of palaces (Chase et al., 2001). The
Maya city of Caracol, Belize, is one of the cities that has yielded
isotope values for both monumental and residential burials with clear
differences in food access, even leading to the term “palace diet” for
those individuals who had better diets within monumental burials (Chase
& Chase, 2001). With this evidence in mind, my project aims to see if it
is possible for a machine learning model to use δ13C and δ15N isotope
values from Caracol to predict if a given burial is monumental or
residential. The scope of this project focuses on burials at Caracol,
but if successful, it could become a useful tool to predict burials in
other cities across the Maya region.

I hypothesize that there are elevated values of δ¹³C and δ¹⁵N isotopes
(maize and meat protein) in monumental burials at Caracol, Belize,
compared to residential burials. Using these distinct isotopic values
can accurately classify the burial context of an individual. If there is
no correlation between isotope values and burial context, then a
regularized logistic regression model using only bone collagen δ¹³C and
δ¹⁵N values will fail to classify individual burial contexts as
residential or monumental. A possible alternate explanation for lower
δ¹³C values, especially in monumental burials where higher values are
expected, is a process called diagenesis. This can deplete δ¹³C after
death through degradation of the bone collagen and the introduction of
external soil carbon, which could lead a logistic regression model to
misclassify a monumental burial as residential. To check that my model
can predict burial context better than random guessing, its raw accuracy
benchmark is 71.4%, though the balanced accuracy benchmark is 50%.

## Materials and methods

### Data

My data comes from the CAMBIO Humans database, but concentrates on the
85 burials from Caracol that have residential or monumental as their
context. I excluded 15 burials whose context is reported as “site core”,
as this class is between residential and monumental spatially and has
isotope values that could be read as either residential or monumental.
Out of 85 total burials, 25 are monumental, and 60 are residential,
although 2 of the monumental individuals have identical burial IDs and
δ¹³C and δ¹⁵N values, so I have counted them as a single individual for
this project, bringing my total down to 84. The limitations here are the
small size of my dataset and the heavy class imbalance.

### Variables

My key variables are the δ¹³C and δ¹⁵N values for each burial. δ¹³C in
bone collagen is representative of plant foods in an individual’s diet,
with C4 plants, like maize, giving higher values than other C3 plants.
δ¹⁵N in bone collagen is an indication of protein consumption, often of
meats like deer or peccary.

### Method

The machine learning method that I used is a regularized logistic
regression classifier, combined with k-fold cross-validation and
bootstrapping, with the following packages: tidymodels, readxl, ggplot2,
and dplyr. In 2024, Tarrant et al. used a logistic regression model on
unidentified human remains in British Columbia to see if it could
classify them into modern/forensic, historical, or archaeological. Their
model was able to find a separation between modern and archaeological
remains, as shown in their Figure 3 plot, although historical and modern
remains group together, as seen in their Figure 4 plot. This machine
learning method works well for my data because it is well suited to
small datasets and low input variables. The main outputs are a decision
boundary and a logistic regression curve.

### Validation

In my first run of this machine learning method, I did not have k-fold
cross-validation or bootstrapping, so on a second run, I added a
stratified 5-fold cross-validation as well as 1,000 stratified
bootstraps during resampling to help with the small and imbalanced
dataset. My first run also split my data into 60%/15%/25% for training,
validation, and testing, respectively. However, for my second run, I
used a 75% training and 25% test split, eliminating the need to select a
15% validation set. The second run is tuned to L1, L2, and Elastic Net
penalties, with the console using whichever has the better parameters,
and all predictors were standardized.

    Data dimensions: 84 3 

    Context counts:


    Residential  Monumental 
             60          24 

![](README_files/figure-commonmark/unnamed-chunk-2-1.png)


    Training set: 63 

    Test set: 21 


    Training proportions:

    # A tibble: 2 × 3
      Context         n  prop
      <fct>       <int> <dbl>
    1 Residential    45 0.714
    2 Monumental     18 0.286


    Test proportions:

    # A tibble: 2 × 3
      Context         n  prop
      <fct>       <int> <dbl>
    1 Residential    15 0.714
    2 Monumental      6 0.286

![](README_files/figure-commonmark/unnamed-chunk-2-2.png)


    Best parameters (selected by Balanced Accuracy):

    # A tibble: 1 × 3
      penalty mixture .config          
        <dbl>   <dbl> <chr>            
    1  0.0464   0.333 pre0_mod064_post0


    Cross-validated metrics across 50 resamples:

    # A tibble: 4 × 3
      .metric       mean std_err
      <chr>        <dbl>   <dbl>
    1 accuracy     0.665  0.0164
    2 bal_accuracy 0.681  0.0185
    3 pr_auc       0.837  0.0152
    4 roc_auc      0.702  0.0211


    Finalized Model Coefficients (Standardized Predictors):

    # A tibble: 3 × 3
      term        estimate penalty
      <chr>          <dbl>   <dbl>
    1 (Intercept)  -0.0930  0.0464
    2 δ13C          0.230   0.0464
    3 δ15N          0.545   0.0464


    Holdout test set metrics:

    # A tibble: 6 × 3
      .metric      .estimator .estimate
      <chr>        <chr>          <dbl>
    1 bal_accuracy binary         0.7  
    2 accuracy     binary         0.714
    3 sens         binary         0.667
    4 spec         binary         0.733
    5 roc_auc      binary         0.744
    6 pr_auc       binary         0.463


    Holdout confusion matrix:

                 Truth
    Prediction    Residential Monumental
      Residential          11          2
      Monumental            4          4

![](README_files/figure-commonmark/unnamed-chunk-2-3.png)


    Majority-class baseline accuracy: 0.714 

    Holdout raw accuracy: 0.714 

    Holdout balanced accuracy (vs. 0.500 random baseline): 0.7 


    --- Analysis complete ---

    Outputs saved to output/

<div id="fig-decision-boundary">

![](README_files/figure-commonmark/fig-decision-boundary-1.png)


Figure 1: The decision boundary created by my logistic regression
showing the overlap between isotope values of residential and monumental
burials.

</div>

## Results

### There is an overlap in isotopic values between residential and monumental burials.

Although there is a difference in isotope values between residential and
monumental burials, there is also clear overlap in the values of many
burials. We can see this in
<a href="#fig-decision-boundary" class="quarto-xref">Figure 1</a>, which
shows the decision boundary for the cross-validated logistic regression.
Here we see the exact band, or line, where the model switches from
predicting a burial as residential to monumental. This border sits
between the (0.4, 0.5\] band and the (0.5, 0.6\] band. The slope of the
bands also shows us the different weight that each isotope value carries
in predicting burial context. The rapid change along the y-axis shows
that δ¹⁵N is the driving predictor for burial context, with monumental
burials generally having higher δ¹⁵N values than residential burials. In
contrast, the shallow slope along the x-axis shows that δ¹³C is a
secondary predictor, with monumental burials showing moderately higher
δ¹³C values as opposed to residential burials.


    Running 1,000 stratified bootstraps for coefficient 95% CIs...


    Bootstrapped 95% Confidence Intervals (Standardized Predictors -> Monumental Context):

    # A tibble: 2 × 8
      term  median_log_odds ci_low_95 ci_high_95 odds_ratio or_ci_low_95
      <chr>           <dbl>     <dbl>      <dbl>      <dbl>        <dbl>
    1 δ13C            0.146   -0.205       0.690       1.16        0.815
    2 δ15N            0.568    0.0703      1.27        1.77        1.07 
    # ℹ 2 more variables: or_ci_high_95 <dbl>, pct_nonzero <dbl>

![](README_files/figure-commonmark/unnamed-chunk-3-1.png)


    ================ δ13C ALONE (Maize / C4 Signal) ================

    # A tibble: 5 × 4
      .metric      cv_mean cv_std_err test_estimate
      <chr>          <dbl>      <dbl>         <dbl>
    1 bal_accuracy   0.560     0.0186         0.55 
    2 pr_auc         0.366     0.0235         0.300
    3 roc_auc        0.557     0.0245         0.533
    4 sens           0.675     0.0353         0.5  
    5 spec           0.444     0.0238         0.6  

    # A tibble: 2 × 6
      term        estimate std.error statistic p.value odds_ratio
      <chr>          <dbl>     <dbl>     <dbl>   <dbl>      <dbl>
    1 (Intercept)  -0.0184     0.214   -0.0861   0.931      0.982
    2 δ13C          0.334      0.240    1.39     0.164      1.40 


    ================ δ15N ALONE (Protein / Trophic Signal) ================

    # A tibble: 5 × 4
      .metric      cv_mean cv_std_err test_estimate
      <chr>          <dbl>      <dbl>         <dbl>
    1 bal_accuracy   0.676     0.0190         0.7  
    2 pr_auc         0.534     0.0300         0.484
    3 roc_auc        0.729     0.0200         0.711
    4 sens           0.693     0.0360         0.667
    5 spec           0.658     0.0176         0.733

    # A tibble: 2 × 6
      term        estimate std.error statistic p.value odds_ratio
      <chr>          <dbl>     <dbl>     <dbl>   <dbl>      <dbl>
    1 (Intercept)   -0.110     0.228    -0.485 0.628        0.895
    2 δ15N           0.718     0.248     2.89  0.00380      2.05 

![](README_files/figure-commonmark/unnamed-chunk-4-1.png)

### Isotope values alone are not an ideal predictor of burial context.

While the second run of the logistic regression classifier, with the
cross-validation and bootstrapping, yielded better results than the
first run, results remain limited. The initial result showed total
overlap between the model’s predictions of burial contexts because the
regularized logistic regression without cross-validation shrank the
coefficients toward zero. As we can see in
<a href="#fig-s-curve" class="quarto-xref">Figure 2</a>, the second run
shows that there is a moderate difference in δ¹³C and δ¹⁵N values
between residential and monumental burials. It is a fine line, but the
majority of monumental burials fall to the right of the P=0.50
classification threshold (log-odds \>0), while most residential burials
fall to the left of it. Substantial overlap persists, with six
monumental burials sitting far to the left of the threshold because of
their lower isotope values, while 17 residential burials fall to the
right of the threshold because of their higher isotope levels. This
shows that the δ¹³C and δ¹⁵N isotope values are not strong enough alone
to reliably predict unknown burials. Furthermore, it does not go beyond
the raw accuracy benchmark of 71.4%, though a balanced benchmark that
accounts for classes being weighted equally (through the
cross-validation) of 50% is easily surpassed by the model, which reaches
71%-74% balanced accuracy.

<div id="fig-s-curve">

![](README_files/figure-commonmark/fig-s-curve-1.png)


Figure 2: This logistic regression plot shows a subtle difference in
isotope values between residential and monumental burials.

</div>

## Discussion

The final results of the cross-validated regression suggest that Caracol
had a complex system of food access that may not easily fit into a
strict binary. Although Chase & Chase (2001) have previously coined the
term “palace diet” to describe food access of elite individuals that
live within palace walls at Caracol, additional work around the site has
shown that individuals in residential areas had elevated maize and
protein levels due to access to their own agricultural fields (Chase &
Chase, 2016). It also showed that one type of burial, adjacent to palace
burials, had the lowest isotope levels across the entire site (Chase &
Chase, 2001).

These findings do not definitively support my hypothesis that a logistic
regression classifier can predict burial context with isotope values
alone, though a relationship between isotope values and burial context
does seem to exist. Two of my greatest limitations were the size of my
dataset and the class imbalance, yet a nuanced interpretation aligns
well with previous findings at Caracol (Chase & Chase, 2016). This
project has found that a modest but clear difference does exist between
the isotope values of monumental burials and residential burials. Still,
some outliers do exist, though some of those with lower δ¹³C values
could be explained by diagenesis, as there are no recorded diagenetic
quality indicators in the database (CAMBIO, 2024).

<div id="fig-box-plot">

![](README_files/figure-commonmark/fig-box-plot-1.png)


Figure 3: A boxplot that looks at the relationship between the burial
context of an individual and their δ¹⁵N isotope values.

</div>

Before running any machine learning models, there was an initial look at
δ¹⁵N values through a classic box plot.
<a href="#fig-box-plot" class="quarto-xref">Figure 3</a> shows just how
much overlap exists between monumental and residential burials, with the
added confusion of the “site core” context. This initial plot shows how
complex food access was in Caracol, yet comparing residential to
monumental burials does show the moderate difference that was found by
the logistic regression. A combined use of machine learning models and
human input and verification was used for this project, as the model did
the background work and gave the output, while a human oversaw the
process and interpreted the results.

This project is a good first step in using machine learning to help
predict future burials, especially those that may not have a clear
context to begin with, though clear problems do exist. Despite this, it
shows promise in detecting the differences in isotope values of
residential and monumental burials, though a more robust dataset would
greatly help any future projects.

## AI use statement

AI was used throughout this project to research topics, help find
sources, and write the R code used. I checked each of these steps by
reading through sources and running the code to check its output. While
I asked AI to help me analyze the figures that I used, my final writing
for these figures is my own. I was also aided by peers in interpreting
results. One of the greatest limitations for me when using AI is my own
initial understanding of a topic. When it is something that I do not
have a good grasp of, it requires more prompting of the AI to clarify
its results or to explain itself. When it is a topic I am more sure of,
it is easier to fact-check the AI and its claims, as it is a known
problem that it does not always make totally accurate claims.

## References

Chase, A. F., Chase, D. Z., & White, C. D. (2001). El paisaje urbano
Maya: La integcion de los espacios construidos y la estructura social en
Caracol, Belice. In A. C. Ruiz, J. I. Ponce de Leon, & C. Martinez
Martinez (Eds.), Reconstruyendo la ciudad Maya: El urbanismo en las
sociedades antiguas (pp. 95–122). Sociedad Espanola de Estudios Mayas.
Chase, A. F., & Chase, Diane. (2001). The royal court of Caracol,
Belize: Its palaces and people. In T. Inomata & S. D. Houston (Eds.),
Royal courts of the ancient Maya: Vol. 2. Data and case studies
(pp. 102–137). Westview Press. Chase, D. Z., & Chase, A. F. (2016).
Caracol, Belize, and changing perceptions of ancient Maya Society.
Journal of Archaeological Research, 25(3), 185–249.
https://doi.org/10.1007/s10814-016-9101-z Ebert, C. E., Hixon, S. W.,
Buckley, G. M., George, R. J., Pacheco-Fores, S. I., Palomo, J. M.,
Sharpe, A. E., Solís-Torres, Ó. R., Davis, J. B., Fernandes, R., &
Kennett, D. J. (2024). The Caribbean and Mesoamerica biogeochemical
isotope overview (CAMBIO). Scientific Data, 11(1).
https://doi.org/10.1038/s41597-024-03167-6 Edwards, K. (2011). A
Proposed Methodology For Predicting The Carbon And Nitrogen Stable
Isotope Measures Of K’inich Yax K’uk Mo,” Copan Dynastic Founder.
University of Central Florida.
https://stars.library.ucf.edu/cgi/viewcontent.cgi?article=2921&context=etd
Kintigh, K. W., Altschul, J. H., Beaudry, M. C., Drennan, R. D., Kinzig,
A. P., Kohler, T. A., Limp, W. F., Maschner, H. D. G., Michener, W. K.,
Pauketat, T. R., Peregrine, P., Sabloff, J. A., Wilkinson, T. J.,
Wright, H. T., & Zeder, M. A. (2014). Grand challenges for archaeology.
Proceedings of the National Academy of Sciences, 111(3), 879–880.
https://doi.org/10.1073/pnas.1324000111 White, C. D., Pendergast, D. M.,
Longstaffe, F. J., & Law, K. R. (2001). Social Complexity and food
systems at Altun ha, Belize: The isotopic evidence. Latin American
Antiquity, 12(4), 371–393. JSTOR. https://www.jstor.org/stable/972085

## Appendix

A. Please see included Tutorial.qmd and session_summary.qmd

    R version 4.5.0 (2025-04-11)
    Platform: x86_64-pc-linux-gnu
    Running under: Debian GNU/Linux 13 (trixie)

    Matrix products: default
    BLAS:   /usr/lib/x86_64-linux-gnu/blas/libblas.so.3.12.1 
    LAPACK: /usr/lib/x86_64-linux-gnu/lapack/liblapack.so.3.12.1;  LAPACK version 3.12.0

    locale:
     [1] LC_CTYPE=C.UTF-8       LC_NUMERIC=C           LC_TIME=C.UTF-8       
     [4] LC_COLLATE=C.UTF-8     LC_MONETARY=C.UTF-8    LC_MESSAGES=C.UTF-8   
     [7] LC_PAPER=C.UTF-8       LC_NAME=C              LC_ADDRESS=C          
    [10] LC_TELEPHONE=C         LC_MEASUREMENT=C.UTF-8 LC_IDENTIFICATION=C   

    time zone: America/Los_Angeles
    tzcode source: system (glibc)

    attached base packages:
    [1] stats     graphics  grDevices utils     datasets  methods   base     

    other attached packages:
     [1] gridExtra_2.3.1    readxl_1.6.0       glmnet_4.1-8       Matrix_1.7-3      
     [5] themis_1.1.0       yardstick_1.5.0    workflowsets_1.1.1 workflows_1.3.0   
     [9] tune_2.1.0         tidyr_1.3.2        tailor_0.1.0       rsample_1.3.2     
    [13] recipes_1.4.0      purrr_1.2.2        parsnip_1.7.0      modeldata_1.6.0   
    [17] infer_1.1.0        ggplot2_4.0.4      dplyr_1.2.1        dials_1.4.5       
    [21] scales_1.4.0       broom_1.0.13       tidymodels_1.5.0  

    loaded via a namespace (and not attached):
     [1] tidyselect_1.2.1    viridisLite_0.4.3   timeDate_4052.112  
     [4] farver_2.1.2        S7_0.2.2            fastmap_1.2.0      
     [7] digest_0.6.39       rpart_4.1.24        timechange_0.4.0   
    [10] lifecycle_1.0.5     survival_3.8-3      magrittr_2.0.5     
    [13] compiler_4.5.0      rlang_1.3.0         tools_4.5.0        
    [16] utf8_1.2.6          yaml_2.3.12         data.table_1.18.6.1
    [19] knitr_1.52          labeling_0.4.3      DiceDesign_1.10    
    [22] RColorBrewer_1.1-3  withr_3.0.3         nnet_7.3-20        
    [25] grid_4.5.0          sparsevctrs_0.4.0   future_1.82.0      
    [28] globals_0.20.0      iterators_1.0.14    MASS_7.3-65        
    [31] isoband_0.3.0       cli_3.6.6           rmarkdown_2.32     
    [34] ragg_1.5.2          generics_0.1.4      otel_0.2.0         
    [37] rstudioapi_0.19.0   future.apply_1.21.0 splines_4.5.0      
    [40] parallel_4.5.0      cellranger_1.1.0    vctrs_0.7.3        
    [43] hardhat_1.4.4       jsonlite_2.0.0      listenv_1.1.0      
    [46] systemfonts_1.3.3   foreach_1.5.2       gower_1.0.2        
    [49] glue_1.8.1          parallelly_1.50.0   codetools_0.2-20   
    [52] shape_1.4.6.1       lubridate_1.9.5     gtable_0.3.6       
    [55] ROSE_0.0-4          tibble_3.3.1        pillar_1.11.1      
    [58] furrr_0.4.0         htmltools_0.5.9     ipred_0.9-16       
    [61] lava_1.11           R6_2.6.1            textshaping_1.0.5  
    [64] evaluate_1.0.5      lattice_0.22-7      backports_1.5.1    
    [67] class_7.3-23        Rcpp_1.1.2          nlme_3.1-168       
    [70] prodlim_2026.03.11  mgcv_1.9-3          xfun_0.62          
    [73] pkgconfig_2.0.3    
