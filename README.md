# README


## Hypothesis

1.  Hypothesis: There are elevated values of δ¹³C and δ¹⁵N isotopes
    (maize and meat protein) in monumental burials at Caracol, Belize,
    compared to residential burials. Using these distinct isotopic
    values can accurately classify the burial context of an individual.

2.  Null hypothesis: A regularized logistic regression model using only
    bone collagen δ¹³C and δ¹⁵N values will fail to classify individual
    burial contexts into residential or monumental at Caracol, Belize,
    due to a lack of relationship between diet and burial context.

3.  Alternative explanation: A process that can alter the post-mortem
    δ¹³C isotope value of a sample is diagenesis, which can deplete δ¹³C
    through degradation of the bone collagen and the introduction of
    external soil carbon. This process would lower δ¹³C values to mimic
    lower maize consumption, which could lead a logistic regression
    model to misclassify a monumental burial as residential.

I used Google’s LLM Gemini to help me translate the variables and the
relationship between them into a testable hypothesis, as well as to edit
the final text.

## Variables

``` r
# Importing the CAMBIO data

# packages needed
library(dplyr)
```


    Attaching package: 'dplyr'

    The following objects are masked from 'package:stats':

        filter, lag

    The following objects are masked from 'package:base':

        intersect, setdiff, setequal, union

``` r
library(readxl)

Caracol_data <- suppressWarnings(
  read_xlsx("data/cambio_humans_v.-1.3.xlsx", .name_repair = "minimal")
) 


isotope_data <- Caracol_data %>%
  select(`Context`, `δ13C`, `δ15N`) %>%
  slice(918:922)
```

There are three key variables needed from the data to test my
hypothesis. The main variables are the δ¹³C and δ¹⁵N isotope values for
each Entry ID and the “Context” variable which tells us the actual
burial context of the Entry ID. With the “Context” being a known
variable that I hope the ML can be trained to predict based off the
isotope values.

The least convincing variable in this dataset is the “Context” as there
is no simple binary, but multiple descriptors possible. The CAMBIO
researchers have standardized the descriptions across all data, but the
original data is pulled from various sources so it is possible that the
contexts are oversimplified or not perfectly represented in the CAMBIO
data.

## A first look without machine learning

``` r
# packages needed for this block
library(tidyverse)
```

    ── Attaching core tidyverse packages ──────────────────────── tidyverse 2.0.0 ──
    ✔ forcats   1.0.1     ✔ readr     2.2.0
    ✔ ggplot2   4.0.4     ✔ stringr   1.6.0
    ✔ lubridate 1.9.5     ✔ tibble    3.3.1
    ✔ purrr     1.2.2     ✔ tidyr     1.3.2
    ── Conflicts ────────────────────────────────────────── tidyverse_conflicts() ──
    ✖ dplyr::filter() masks stats::filter()
    ✖ dplyr::lag()    masks stats::lag()
    ℹ Use the conflicted package (<http://conflicted.r-lib.org/>) to force all conflicts to become errors

``` r
Caracol_data <- suppressWarnings(
  read_xlsx("data/cambio_humans_v.-1.3.xlsx", .name_repair = "minimal")
)

N15_data <- Caracol_data %>%
  select(`Context`, `δ15N`) %>%
  slice(853:867, 918:1002) %>%
  filter(!is.na(`δ15N`), !is.na(`Context`)) %>%
  filter(`Context` %in% c("Residential", "Monumental", "Site Core"))

N15_data %>%
  mutate(Context = factor(Context, levels = c("Residential", "Site Core", "Monumental"))) %>% 
  ggplot(aes(x = Context, y = `δ15N`, fill = Context)) +
  geom_boxplot(alpha = 0.7, outlier.shape = 16, outlier.size = 2) +
  geom_jitter(width = 0.15, alpha = 0.4, color = "black") + 
  scale_fill_brewer(palette = "Set2") +
  labs(
    title = "Distribution of δ15N Isotope Values by Context at Caracol",
    x = "Archaeological Context",
    y = expression(paste(delta^{15}, "N Value (\u2030)")),
    fill = "Context"
  ) +
  theme_minimal(base_size = 14) +
  theme(
    legend.position = "none", 
    plot.title = element_text(face = "bold", hjust = 0.5),
    panel.grid.minor = element_blank()
  )
```

<div id="fig-plot">

![](README_files/figure-commonmark/fig-plot-1.png)


Figure 1: A boxplot that looks at the relationship between the burial
context of an individual and their δ¹⁵N isotope values.

</div>

In <a href="#fig-plot" class="quarto-xref">Figure 1</a> we can see the
relationship between δ¹⁵N and the burial context of individuals found at
Caracol from the CAMBIO data. There is a clear distinction between the
residential and monumental contexts where individuals in the monumental
context tend to have higher δ¹⁵N levels, showing that these individuals
had more access to δ¹⁵N rich foods like deer and peccary. This
difference in animal protein consumption between monumental burials and
residential burials shows that individuals, possibly elite, had higher
access to animal protein, and could further show the possible control
that elites had over food resources.

What I hope the ML model will be able to do is to find the same
patterns, that δ¹⁵N and δ¹³C have a strong correlation to burial
context, and then be able to predict burial context based on that
correlation. The boxplot here shows a lot of overlap between the
residential and monumental contexts, as well as some outliers in the
residential burials, which I hope the ML model can help make sense of.
While this plot is only showing δ¹⁵N levels for individuals I still
wonder if this will confuse the ML model or show that there is less of a
distinction in access to animal protein between these burial contexts
than previously thought.

## Predictions

My expected output will look like a scatter plot. The benchmark for my
data will be for the ML model to do better than random guessing. Based
on available information for the data at Caracol, there are 78
individuals that either have residential or monumental listed as their
burial context. Of these, 22 are listed as monumental and 56 as
residential. By randomly guessing the burial context of these 78
individuals I should be able to correctly guess the context 0.718 of the
time, or 71.8% of the time. The ML model will have to predict the burial
context at a higher rate than this in order to confirm that burial
context can be predicted using the δ¹⁵N and δ¹³C levels of an
individual.

If my hypothesis is right, the output will look like a scatter plot with
higher δ¹⁵N and δ¹³C values grouped together and lower values also
grouped together, and the predictions of the ML should align with higher
values being predicted as a monumental burial. The benchmark will show
whether the ML model is predicting burial context better than random
guessing alone.

If my null hypothesis is right, the output will look like a scatter plot
with no clear grouping and a lot of overlapping, and the benchmark will
show that the ML model is no better at predicting burial context than
random guessing would be.

If my alternative explanation is right, the output will look like a
scatter plot that has more groups in the lower values of δ¹⁵N and δ¹³C
even when they are monumental burials, and the benchmark will show even
monumental burials may be incorrectly classified as residential
regardless of isotope levels.

``` r
source("caracol_logistic_regression.R")
```

    ── Attaching packages ────────────────────────────────────── tidymodels 1.5.0 ──

    ✔ broom        1.0.13     ✔ rsample      1.3.2 
    ✔ dials        1.4.5      ✔ tailor       0.1.0 
    ✔ infer        1.1.0      ✔ tune         2.1.0 
    ✔ modeldata    1.6.0      ✔ workflows    1.3.0 
    ✔ parsnip      1.7.0      ✔ workflowsets 1.1.1 
    ✔ recipes      1.4.0      ✔ yardstick    1.5.0 

    ── Conflicts ───────────────────────────────────────── tidymodels_conflicts() ──
    ✖ scales::discard() masks purrr::discard()
    ✖ dplyr::filter()   masks stats::filter()
    ✖ recipes::fixed()  masks stringr::fixed()
    ✖ dplyr::lag()      masks stats::lag()
    ✖ yardstick::spec() masks readr::spec()
    ✖ recipes::step()   masks stats::step()

    New names:
    • `± error` -> `± error...33`
    • `± error` -> `± error...35`
    • `± error` -> `± error...37`
    • `± error` -> `± error...39`
    • `± error` -> `± error...41`
    • `± error` -> `± error...44`
    • `± error` -> `± error...73`
    • `± error` -> `± error...76`

    Data dimensions: 84 3 
    Context counts:

    Residential  Monumental 
             60          24 


    Training set: 50 
    Validation set: 11 
    Test set: 23 
    Train+Val combined: 61 

    Training proportions:
    # A tibble: 2 × 3
      Context         n  prop
      <fct>       <int> <dbl>
    1 Residential    36  0.72
    2 Monumental     14  0.28

    Test proportions:
    # A tibble: 2 × 3
      Context         n  prop
      <fct>       <int> <dbl>
    1 Residential    16 0.696
    2 Monumental      7 0.304

    Tuning grid:
    # A tibble: 100 × 2
        penalty mixture
          <dbl>   <dbl>
     1 0.0001         0
     2 0.000278       0
     3 0.000774       0
     4 0.00215        0
     5 0.00599        0
     6 0.0167         0
     7 0.0464         0
     8 0.129          0
     9 0.359          0
    10 1              0
    # ℹ 90 more rows

![](README_files/figure-commonmark/unnamed-chunk-2-1.png)


    Best parameters:
    # A tibble: 1 × 3
      penalty mixture .config          
        <dbl>   <dbl> <chr>            
    1   0.359   0.556 pre0_mod086_post0

    Test set metrics:
    # A tibble: 4 × 3
      .metric     .estimator .estimate
      <chr>       <chr>          <dbl>
    1 accuracy    binary         0.696
    2 kap         binary         0    
    3 mn_log_loss binary         0.988
    4 roc_auc     binary         0.5  

    Confusion matrix:
                 Truth
    Prediction    Residential Monumental
      Residential          16          7
      Monumental            0          0

![](README_files/figure-commonmark/unnamed-chunk-2-2.png)

![](README_files/figure-commonmark/unnamed-chunk-2-3.png)

![](README_files/figure-commonmark/unnamed-chunk-2-4.png)


    Baseline accuracy (majority class): 0.714 
    Test accuracy: 0.696 
    Improvement over baseline: -0.019 

    --- Analysis complete ---
    Outputs saved to output/

## Methods

The machine learning method that I used is a regularized logistic
regression classifier with the following packages: tidymodels, readxl,
ggplot2, and dplyr. In 2024, Tarrant et al. used a logistic regression
model on unidentified human remains in British Columbia to see if it
could classify them into modern/forensic, historical, or archaeological.
Their model was able to find a separation between modern and
archaeological remains as shown in their Figure 3 plot, although
historical and modern remains group together, as seen in their Figure 4
plot. The key input variables from my data are columns AF and AH, which
are the δ¹³C and δ¹⁵N isotope values respectively. The data was split
into training, validation, and test data in a 60%/15%/25% split, as is
suggested by the tutorial I followed. My benchmark is 71.4% which is the
likelihood that any given burial is a residential burial if you were to
randomly guess. This is calculated by dividing the greater of the two
possible contexts, residential, which is 60, by the total of my dataset,
which is 84.

Sources for this section: CAMBIO human isotopic dataset - Pandora.
(2025). Pandoradata.Earth.
https://pandoradata.earth/dataset/cambio-human-isotopic-dataset Tarrant,
D., Yazedjian, L., Hepburn, J., Fonseca, S., Talamo, S., & Richards, M.
(2024). The use of dietary isotopes as a preliminary step in the death
investigation of unidentified skeletal human remains in British
Columbia, Canada. Journal of Forensic Sciences.
https://doi.org/10.1111/1556-4029.15653

## Results

``` r
library(readr)
library(knitr)

benchmark_comparison <- read_csv("output/benchmark_comparison.csv")
```

    Rows: 7 Columns: 4
    ── Column specification ────────────────────────────────────────────────────────
    Delimiter: ","
    chr (4): Metric, Majority-Class Baseline, Regularized Logistic Regression, D...

    ℹ Use `spec()` to retrieve the full column specification for this data.
    ℹ Specify the column types or set `show_col_types = FALSE` to quiet this message.

``` r
kable(head(benchmark_comparison, 10))
```

<div id="tbl-benchmark">

Table 1: Benchmark Comparison

<div class="cell-output-display">

| Metric | Majority-Class Baseline | Regularized Logistic Regression | Difference |
|:---|:---|:---|:---|
| Accuracy | 0.714285714285714 | 0.695652173913043 | -0.0186335403726708 |
| ROC AUC | 0.5 | 0.5 | 0 |
| Cohen’s Kappa | 0 | 0 | 0 |
| Log Loss | 0.336472236621213 | 0.988232953637342 | 0.651760717016129 |
| Majority Class | Residential | Residential (all predictions) | — |
| Majority Class % (full data) | 71.4% | 69.6% | -1.9% |
| Majority Class % (test set) | 69.6% | 69.6% | 0.0% |

</div>

</div>

<a href="#tbl-benchmark" class="quarto-xref">Table 1</a> shows the
comparison of my regularized logistic regression classifier to my
benchmark. It shows how my ML model is making predictions well below my
benchmark, meaning it is no better than random guessing at predicting
burial context.

``` r
knitr::include_graphics("output/isotope_distributions.png")
```

<div id="fig-boxplot">

![](output/isotope_distributions.png)


Figure 2: A boxplot showing both δ¹³C and δ¹⁵N isotope values of all
burials in my dataset.

</div>

In <a href="#fig-boxplot" class="quarto-xref">Figure 2</a> we see the
δ¹³C and δ¹⁵N isotope values of all burials side by side. My first look,
<a href="#fig-plot" class="quarto-xref">Figure 1</a>, was a boxplot of
δ¹⁵N isotopes that showed no difference in the isotope data, which
correlates with diet, between residential and monumental burials. This
new boxplot adds the δ¹³C isotopes which shows the same thing as the
δ¹⁵N isotope boxplot showed, which is that there is no difference in
diet between the residential and monumental burials.

``` r
knitr::include_graphics("output/decision_boundary.png")
```

<div id="fig-decision-boundary">

![](output/decision_boundary.png)


Figure 3: The decision boundary created by my logistic regression
classifier.

</div>

<a href="#fig-decision-boundary" class="quarto-xref">Figure 3</a> shows
that there is no clustering of residential or monumental burials,
something we would expect to see if there was a difference between the
isotope values of different burial contexts. The purple background
further supports this, as it would not be a single color over the entire
background if there was a detectable difference between the δ¹³C and
δ¹⁵N isotope values of different burial contexts. The P(Monumental) on
<a href="#fig-decision-boundary" class="quarto-xref">Figure 3</a> shows
that my regularized logistic regression classifier did learn that 20-30%
of the burials are monumental, while 70-80% are residential.

My models output falls below the benchmark that I set. This result
aligns most with my null hypothesis. My null hypothesis stated that my
ML model would fail to classify burials because of a lack of correlation
between diet and burial context, meaning there is no difference in the
diets of individuals buried in residential and monumental contexts. One
thing that I will look at before the final report is whether an
unregularized logistic regression classifier might give me a slightly
different conclusion, or not. The Nemotron Ultra AI suggested that I try
a standard logistic regression to see if there are any detectable
differences at all, even if they are small or subtle.
