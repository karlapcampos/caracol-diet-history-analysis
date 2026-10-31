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
    ✔ ggplot2   4.0.3     ✔ stringr   1.6.0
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
  slice(853:857, 918:1002) %>%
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
