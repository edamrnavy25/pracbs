# Business Statistics using Python Lab (26MCAL101)

Complete, standalone Python solutions organized by **topic** with bundled offline datasets in `data/`.

## Quick Setup on College PC (Downloads Folder)

**Windows Command Prompt (`cmd`):**
```cmd
cd /d %USERPROFILE%\Downloads && git clone https://github.com/edamrnavy25/pracbs.git dataset && cd dataset
```

**Windows PowerShell:**
```powershell
cd $HOME\Downloads; git clone https://github.com/edamrnavy25/pracbs.git dataset; cd dataset
```

**Linux / Git Bash:**
```bash
cd ~/Downloads && git clone https://github.com/edamrnavy25/pracbs.git dataset && cd dataset
```

Install dependencies (if missing) and run any script:
```bash
pip install -r requirements.txt
python titanic_probability_bayes_theorem.py
```

## Topic Index

| File | Topic | Dataset |
| :--- | :--- | :--- |
| `arithmetic_user_defined_functions.py` | Addition, subtraction, multiplication & division via user-defined functions | Interactive |
| `prime_number_checker_range.py` | Prime number checker & primes between 1 and n | Interactive |
| `armstrong_number_checker_range.py` | Armstrong number checker & range display | Interactive |
| `perfect_number_checker_1_to_1000.py` | Perfect number checker & perfect numbers between 1 and 1000 | Interactive |
| `number_frequency_dictionary.py` | List of numbers to frequency dictionary | Interactive |
| `titanic_probability_bayes_theorem.py` | Probability, conditional probability & Bayes' Theorem | `data/titanic.csv` |
| `titanic_eda_descriptive_stats.py` | Exploratory data analysis & descriptive statistics | `data/titanic.csv` |
| `titanic_chi_square_inferential_stats.py` | Chi-Square tests & inferential statistics | `data/titanic.csv` |
| `mall_customers_t_test_z_test.py` | Hypothesis testing using t-test and z-test | `data/Mall_Customers.csv` |
| `mall_customers_variability_correlation.py` | Customer demographics, measures of variability & correlation | `data/Mall_Customers.csv` |
| `car_price_multiple_linear_regression.py` | Multiple Linear Regression for car price prediction | `data/CarPrice_Assignment.csv` |
| `house_price_simple_linear_regression.py` | Simple Linear Regression (price vs area) | `data/Housing.csv` |
| `business_regression_advertising_sales.py` | Regression techniques (Linear, Ridge, Lasso, Polynomial) for sales | `data/Advertising.csv` |
| `social_network_ads_logistic_regression.py` | Logistic Regression binary classification | `data/Social_Network_Ads.csv` |
| `students_performance_descriptive_stats.py` | Students' academic performance descriptive statistics | `data/StudentsPerformance.csv` |
| `discrete_distributions_poisson_binomial.py` | Poisson probabilities & Binomial/Poisson distributions | `data/retail_transactions.csv` |
| `normal_distribution_central_limit_theorem.py` | Normal Distribution characteristics & Central Limit Theorem | Simulation |
| `retail_sales_least_squares_trend.py` | Trend measurement using the Least Squares Method | `data/retail_sales.csv` |
| `monthly_sales_exponential_smoothing.py` | Forecasting future values using Exponential Smoothing | `data/monthly_sales.csv` |
| `air_passengers_time_series_components.py` | Time series components decomposition & stationarity | `data/AirPassengers.csv` |
| `superstore_sales_eda_visualization.py` | Retail sales descriptive statistics & visualization | `data/SampleSuperstore.csv` |
| `superstore_sales_anova.py` | One-Way ANOVA & Tukey HSD across product categories | `data/SampleSuperstore.csv` |
| `iris_karl_pearson_correlation.py` | Karl Pearson's Correlation Coefficient among numerical variables | `sklearn.datasets.load_iris` |
| `consumer_price_index_numbers.py` | Index Numbers for consumer prices (Laspeyres, Paasche, Fisher, CPI) | `data/cpi_index.csv` |
