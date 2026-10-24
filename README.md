# Learning ridge logistic regression in R
Karla Campos

``` r
# needed packages for code
library(tidymodels)
```

    ── Attaching packages ────────────────────────────────────── tidymodels 1.5.0 ──

    ✔ broom        1.0.13     ✔ recipes      1.4.0 
    ✔ dials        1.4.4      ✔ rsample      1.3.2 
    ✔ dplyr        1.2.1      ✔ tailor       0.1.0 
    ✔ ggplot2      4.0.3      ✔ tidyr        1.3.2 
    ✔ infer        1.1.0      ✔ tune         2.1.0 
    ✔ modeldata    1.6.0      ✔ workflows    1.3.0 
    ✔ parsnip      1.6.1      ✔ workflowsets 1.1.1 
    ✔ purrr        1.2.2      ✔ yardstick    1.4.0 

    ── Conflicts ───────────────────────────────────────── tidymodels_conflicts() ──
    ✖ purrr::discard() masks scales::discard()
    ✖ dplyr::filter()  masks stats::filter()
    ✖ dplyr::lag()     masks stats::lag()
    ✖ recipes::step()  masks stats::step()

``` r
library(readr)
```

    Attaching package: 'readr'

    The following object is masked from 'package:yardstick':

        spec

    The following object is masked from 'package:scales':

        col_factor

``` r
library(vip)
```

    Attaching package: 'vip'

    The following object is masked from 'package:utils':

        vi

## Introduction

The tutorial that I will be using is about hotel stays at this website:
https://www.tidymodels.org/start/case-study/#first-model

The paper that I read by Caruana and Wilson (2026) was about applying
elastic net multinomial logistic regression to Acheulian handaxes to see
if the expertise of the maker could be predicted. In this model the
researchers actually combine the penalty results from both lasso and
ridge regression to obtain more ideal parameters for this data. Figures
3 and 4 show tuning of their parameters and cross-validation done.

## Tutorial

``` r
hotels <- 
  read_csv("https://tidymodels.org/start/case-study/hotels.csv") |>
  mutate(across(where(is.character), as.factor))
```

    Rows: 50000 Columns: 23
    ── Column specification ────────────────────────────────────────────────────────
    Delimiter: ","
    chr  (11): hotel, children, meal, country, market_segment, distribution_chan...
    dbl  (11): lead_time, stays_in_weekend_nights, stays_in_week_nights, adults,...
    date  (1): arrival_date

    ℹ Use `spec()` to retrieve the full column specification for this data.
    ℹ Specify the column types or set `show_col_types = FALSE` to quiet this message.

``` r
dim(hotels)
```

    [1] 50000    23

``` r
#> [1] 50000    23

glimpse(hotels)
```

    Rows: 50,000
    Columns: 23
    $ hotel                          <fct> City_Hotel, City_Hotel, Resort_Hotel, R…
    $ lead_time                      <dbl> 217, 2, 95, 143, 136, 67, 47, 56, 80, 6…
    $ stays_in_weekend_nights        <dbl> 1, 0, 2, 2, 1, 2, 0, 0, 0, 2, 1, 0, 1, …
    $ stays_in_week_nights           <dbl> 3, 1, 5, 6, 4, 2, 2, 3, 4, 2, 2, 1, 2, …
    $ adults                         <dbl> 2, 2, 2, 2, 2, 2, 2, 0, 2, 2, 2, 1, 2, …
    $ children                       <fct> none, none, none, none, none, none, chi…
    $ meal                           <fct> BB, BB, BB, HB, HB, SC, BB, BB, BB, BB,…
    $ country                        <fct> DEU, PRT, GBR, ROU, PRT, GBR, ESP, ESP,…
    $ market_segment                 <fct> Offline_TA/TO, Direct, Online_TA, Onlin…
    $ distribution_channel           <fct> TA/TO, Direct, TA/TO, TA/TO, Direct, TA…
    $ is_repeated_guest              <dbl> 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, …
    $ previous_cancellations         <dbl> 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, …
    $ previous_bookings_not_canceled <dbl> 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, …
    $ reserved_room_type             <fct> A, D, A, A, F, A, C, B, D, A, A, D, A, …
    $ assigned_room_type             <fct> A, K, A, A, F, A, C, A, D, A, D, D, A, …
    $ booking_changes                <dbl> 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, …
    $ deposit_type                   <fct> No_Deposit, No_Deposit, No_Deposit, No_…
    $ days_in_waiting_list           <dbl> 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, …
    $ customer_type                  <fct> Transient-Party, Transient, Transient, …
    $ average_daily_rate             <dbl> 80.75, 170.00, 8.00, 81.00, 157.60, 49.…
    $ required_car_parking_spaces    <fct> none, none, none, none, none, none, non…
    $ total_of_special_requests      <dbl> 1, 3, 2, 1, 4, 1, 1, 1, 1, 1, 0, 1, 0, …
    $ arrival_date                   <date> 2016-09-01, 2017-08-25, 2016-11-19, 20…

``` r
#> Rows: 50,000
#> Columns: 23
#> $ hotel                          <fct> City_Hotel, City_Hotel, Resort_Hotel, R…
#> $ lead_time                      <dbl> 217, 2, 95, 143, 136, 67, 47, 56, 80, 6…
#> $ stays_in_weekend_nights        <dbl> 1, 0, 2, 2, 1, 2, 0, 0, 0, 2, 1, 0, 1, …
#> $ stays_in_week_nights           <dbl> 3, 1, 5, 6, 4, 2, 2, 3, 4, 2, 2, 1, 2, …
#> $ adults                         <dbl> 2, 2, 2, 2, 2, 2, 2, 0, 2, 2, 2, 1, 2, …
#> $ children                       <fct> none, none, none, none, none, none, chi…
#> $ meal                           <fct> BB, BB, BB, HB, HB, SC, BB, BB, BB, BB,…
#> $ country                        <fct> DEU, PRT, GBR, ROU, PRT, GBR, ESP, ESP,…
#> $ market_segment                 <fct> Offline_TA/TO, Direct, Online_TA, Onlin…
#> $ distribution_channel           <fct> TA/TO, Direct, TA/TO, TA/TO, Direct, TA…
#> $ is_repeated_guest              <dbl> 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, …
#> $ previous_cancellations         <dbl> 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, …
#> $ previous_bookings_not_canceled <dbl> 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, …
#> $ reserved_room_type             <fct> A, D, A, A, F, A, C, B, D, A, A, D, A, …
#> $ assigned_room_type             <fct> A, K, A, A, F, A, C, A, D, A, D, D, A, …
#> $ booking_changes                <dbl> 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, …
#> $ deposit_type                   <fct> No_Deposit, No_Deposit, No_Deposit, No_…
#> $ days_in_waiting_list           <dbl> 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, …
#> $ customer_type                  <fct> Transient-Party, Transient, Transient, …
#> $ average_daily_rate             <dbl> 80.75, 170.00, 8.00, 81.00, 157.60, 49.…
#> $ required_car_parking_spaces    <fct> none, none, none, none, none, none, non…
#> $ total_of_special_requests      <dbl> 1, 3, 2, 1, 4, 1, 1, 1, 1, 1, 0, 1, 0, …
#> $ arrival_date                   <date> 2016-09-01, 2017-08-25, 2016-11-19, 20…

hotels |> 
  count(children) |> 
  mutate(prop = n/sum(n))
```

    # A tibble: 2 × 3
      children     n   prop
      <fct>    <int>  <dbl>
    1 children  4038 0.0808
    2 none     45962 0.919 

``` r
#> # A tibble: 2 × 3
#>   children     n   prop
#>   <fct>    <int>  <dbl>
#> 1 children  4038 0.0808
#> 2 none     45962 0.919
```

The first step is to load in the data that we will work with. In this
case it is hotel booking data, and the goal is to predict which stays
were with children or babies based on other characteristics of the stay,
like how much they paid.

``` r
set.seed(123)
splits      <- initial_validation_split(hotels, strata = children,
                                        prop = c(0.60, 0.15))

hotel_train <- training(splits)
hotel_val   <- validation(splits)
hotel_test  <- testing(splits)
hotel_other <- bind_rows(hotel_train, hotel_val)

# training set proportions by children
hotel_train |>
  count(children) |>
  mutate(prop = n/sum(n))
```

    # A tibble: 2 × 3
      children     n   prop
      <fct>    <int>  <dbl>
    1 children  2364 0.0788
    2 none     27636 0.921 

``` r
#> # A tibble: 2 × 3
#>   children     n   prop
#>   <fct>    <int>  <dbl>
#> 1 children  2364 0.0788
#> 2 none     27636 0.921

# test set proportions by children
hotel_test  |>
  count(children) |>
  mutate(prop = n/sum(n))
```

    # A tibble: 2 × 3
      children     n   prop
      <fct>    <int>  <dbl>
    1 children  1043 0.0834
    2 none     11458 0.917 

``` r
#> # A tibble: 2 × 3
#>   children     n   prop
#>   <fct>    <int>  <dbl>
#> 1 children  1043 0.0834
#> 2 none     11458 0.917

val_set <- validation_set(splits)
val_set
```

    # A tibble: 1 × 2
      splits               id        
      <list>               <chr>     
    1 <split [30000/7499]> validation

``` r
#> # A tibble: 1 × 2
#>   splits               id        
#>   <list>               <chr>     
#> 1 <split [30000/7499]> validation
```

The second step is to split the data in 3 ways: a training set, a
validation set, a test set. For this tutorial we use a “stratified
sampling” method where the data is split into strata, or groups, with
only one characteristic that defines the group. Each data can fit only
one group before taking random samples from each strata.

``` r
lr_mod <- 
  logistic_reg(penalty = tune(), mixture = 1) |> 
  set_engine("glmnet")

holidays <- c("AllSouls", "AshWednesday", "ChristmasEve", "Easter", 
              "ChristmasDay", "GoodFriday", "NewYearsDay", "PalmSunday")

lr_recipe <- 
  recipe(children ~ ., data = hotel_other) |> 
  step_date(arrival_date) |> 
  step_holiday(arrival_date, holidays = holidays) |> 
  step_rm(arrival_date) |> 
  step_dummy(all_nominal_predictors()) |> 
  step_zv(all_predictors()) |> 
  step_normalize(all_predictors())

lr_workflow <- 
  workflow() |> 
  add_model(lr_mod) |> 
  add_recipe(lr_recipe)
```

Here we write in which model we want to use, in this case a penalized
logistic regression model. Then we create a “recipe” to prepare the data
for the model. This lets us define the outcome variable and set
predictors. Using the “step\_” function to modify the data. Using a
“recipe” also makes sure the rules set are only applied to training
data.

``` r
lr_reg_grid <- tibble(penalty = 10^seq(-4, -1, length.out = 30))

lr_reg_grid |> top_n(-5) # lowest penalty values
```

    Selecting by penalty

    # A tibble: 5 × 1
       penalty
         <dbl>
    1 0.0001  
    2 0.000127
    3 0.000161
    4 0.000204
    5 0.000259

``` r
#> Selecting by penalty
#> # A tibble: 5 × 1
#>    penalty
#>      <dbl>
#> 1 0.0001  
#> 2 0.000127
#> 3 0.000161
#> 4 0.000204
#> 5 0.000259
lr_reg_grid |> top_n(5)  # highest penalty values
```

    Selecting by penalty

    # A tibble: 5 × 1
      penalty
        <dbl>
    1  0.0386
    2  0.0489
    3  0.0621
    4  0.0788
    5  0.1   

``` r
#> Selecting by penalty
#> # A tibble: 5 × 1
#>   penalty
#>     <dbl>
#> 1  0.0386
#> 2  0.0489
#> 3  0.0621
#> 4  0.0788
#> 5  0.1
```

Next we set up a grid with penalty values to tune. In this case we only
have one hyper-parameter so we set the grid with 30 values.

``` r
lr_res <- 
  lr_workflow |> 
  tune_grid(val_set,
            grid = lr_reg_grid,
            control = control_grid(save_pred = TRUE),
            metrics = metric_set(roc_auc))


lr_plot <- 
  lr_res |> 
  collect_metrics() |> 
  ggplot(aes(x = penalty, y = mean)) + 
  geom_point() + 
  geom_line() + 
  ylab("Area under the ROC Curve") +
  scale_x_log10(labels = scales::label_number())

lr_plot 

top_models <-
  lr_res |> 
  show_best(metric = "roc_auc", n = 15) |> 
  arrange(penalty) 
top_models
```

    # A tibble: 15 × 7
        penalty .metric .estimator  mean     n std_err .config         
          <dbl> <chr>   <chr>      <dbl> <int>   <dbl> <chr>           
     1 0.0001   roc_auc binary     0.866     1      NA pre0_mod01_post0
     2 0.000127 roc_auc binary     0.866     1      NA pre0_mod02_post0
     3 0.000161 roc_auc binary     0.866     1      NA pre0_mod03_post0
     4 0.000204 roc_auc binary     0.867     1      NA pre0_mod04_post0
     5 0.000259 roc_auc binary     0.867     1      NA pre0_mod05_post0
     6 0.000329 roc_auc binary     0.867     1      NA pre0_mod06_post0
     7 0.000418 roc_auc binary     0.867     1      NA pre0_mod07_post0
     8 0.000530 roc_auc binary     0.867     1      NA pre0_mod08_post0
     9 0.000672 roc_auc binary     0.867     1      NA pre0_mod09_post0
    10 0.000853 roc_auc binary     0.867     1      NA pre0_mod10_post0
    11 0.00108  roc_auc binary     0.867     1      NA pre0_mod11_post0
    12 0.00137  roc_auc binary     0.867     1      NA pre0_mod12_post0
    13 0.00174  roc_auc binary     0.866     1      NA pre0_mod13_post0
    14 0.00221  roc_auc binary     0.865     1      NA pre0_mod14_post0
    15 0.00281  roc_auc binary     0.864     1      NA pre0_mod15_post0

``` r
#> # A tibble: 15 × 7
#>     penalty .metric .estimator  mean     n std_err .config         
#>       <dbl> <chr>   <chr>      <dbl> <int>   <dbl> <chr>           
#>  1 0.0001   roc_auc binary     0.866     1      NA pre0_mod01_post0
#>  2 0.000127 roc_auc binary     0.866     1      NA pre0_mod02_post0
#>  3 0.000161 roc_auc binary     0.866     1      NA pre0_mod03_post0
#>  4 0.000204 roc_auc binary     0.867     1      NA pre0_mod04_post0
#>  5 0.000259 roc_auc binary     0.867     1      NA pre0_mod05_post0
#>  6 0.000329 roc_auc binary     0.867     1      NA pre0_mod06_post0
#>  7 0.000418 roc_auc binary     0.867     1      NA pre0_mod07_post0
#>  8 0.000530 roc_auc binary     0.867     1      NA pre0_mod08_post0
#>  9 0.000672 roc_auc binary     0.867     1      NA pre0_mod09_post0
#> 10 0.000853 roc_auc binary     0.867     1      NA pre0_mod10_post0
#> 11 0.00108  roc_auc binary     0.867     1      NA pre0_mod11_post0
#> 12 0.00137  roc_auc binary     0.867     1      NA pre0_mod12_post0
#> 13 0.00174  roc_auc binary     0.866     1      NA pre0_mod13_post0
#> 14 0.00221  roc_auc binary     0.865     1      NA pre0_mod14_post0
#> 15 0.00281  roc_auc binary     0.864     1      NA pre0_mod15_post0
```

<div id="fig-plot">

![](README_files/figure-commonmark/fig-plot-1.png)

Figure 1: Tuning Curve

</div>

In this step we are looking for which penalty values perform best in the
model, with the goal of finding how many values we need for a good
prediction.

``` r
lr_best <- 
  lr_res |> 
  collect_metrics() |> 
  arrange(penalty) |> 
  slice(12)
lr_best
```

    # A tibble: 1 × 7
      penalty .metric .estimator  mean     n std_err .config         
        <dbl> <chr>   <chr>      <dbl> <int>   <dbl> <chr>           
    1 0.00137 roc_auc binary     0.867     1      NA pre0_mod12_post0

``` r
#> # A tibble: 1 × 7
#>   penalty .metric .estimator  mean     n std_err .config         
#>     <dbl> <chr>   <chr>      <dbl> <int>   <dbl> <chr>           
#> 1 0.00137 roc_auc binary     0.867     1      NA pre0_mod12_post0

lr_auc <- 
  lr_res |> 
  collect_predictions(parameters = lr_best) |> 
  roc_curve(children, .pred_children) |> 
  mutate(model = "Logistic Regression")

autoplot(lr_auc)
```

<div id="fig-curve">

![](README_files/figure-commonmark/fig-curve-1.png)

Figure 2: Model Performance

</div>

Here we selected a value in the previous plot that is close to where the
curve starts to decline, showing a decline in model performance. We use
this on the validation set of data to create this curve that shows us
the performance of the model.

In <a href="#fig-plot" class="quarto-xref">Figure 1</a> we can see that
the model works best with smaller penalties, although there is not much
of a difference until the far right, where the curve starts to drop.
There is no single peak, which would be the best penalty value to work
with for the test data, but we can still choose a good parameter to work
with. For my own dataset, this will be helpful in identifying parameters
for the isotope data that can then help make distinctions between the
diets of various individuals.

## How This Method Works

1.  One row of data in this example is one hotel stay, including
    information like how long the stay was and how much the room cost
    per night. The main column used is arrival_date.
2.  What we get is a plot that can give us the ideal penalty values to
    use in the testing data.
3.  This is a supervised method that is trained on known examples.
4.  In this tutorial we use
    <a href="#fig-curve" class="quarto-xref">Figure 2</a> to check if we
    are getting good results or not.

## My Data

My data has 90 columns and 8,699 rows. One row is a single “Entry ID”
which represents an isotopic measurement taken from an individual,
although it should be noted that multiple isotope measurements from one
individual each have their own row. The goal would be to train the model
on the Carbon-13 and Nitrogen-15 columns to predict burial context,
which has a separate column.

## What would change for my archaeological data?

The first thing that would need to be cleaned up is combining rows into
a single individual, if more than one isotope analysis row is entered
for them. Many things could possibly go wrong, with cleaning the data,
and with the sample size for this specific area, Caracol, being fairly
small compared to the broader dataset. Without ML an archaeologist might
use a scatter plot and visually make a separation between residential
and monumental contexts. Once separated they may find the mean and
standard deviation for each group. Then test through various methods.

## Sources

Caruana, M. V., & Wilson, C. G. (2026). Identifying expert-made handaxes
from the Amanzi Springs Acheulian site (South Africa) using elastic net
multinomial logistic regression. Journal of Paleolithic Archaeology, 9,
Article 25. doi.org Tidymodels. (n.d.). A predictive modeling case
study. https://www.tidymodels.org/start/case-study/#first-model
