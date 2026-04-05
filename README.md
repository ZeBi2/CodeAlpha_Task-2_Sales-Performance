# CodeAlpha_Task-2_Sales-Performance
## A Comparative Study of Advertising Spend Impact on Sales Performance
## ABSTRACT
This thesis presents a comprehensive comparative analysis of machine learning models for sales prediction using advertising expenditure data. The study utilizes the classic Advertising dataset, which contains spending on TV, Radio, and Newspaper channels along with corresponding sales figures. Two regression models Linear Regression and Random Forest Regressor are implemented, trained, and evaluated on this dataset. The Linear Regression model achieved an R² score of 0.899, while the Random Forest model significantly outperformed it with an R² score of 0.984. Feature coefficient analysis revealed that Radio advertising has the highest per-unit impact on sales at 0.189, followed by TV at 0.045, while Newspaper shows a negligible effect of only 0.003. Residual analysis confirmed that the Linear Regression model satisfies key assumptions including normality and homoscedasticity. Visualizations including correlation heatmaps, pairplots, actual-versus-predicted plots, and residual plots provided intuitive insights into the relationships between variables. The findings demonstrate that ensemble methods like Random Forest can substantially improve prediction accuracy for sales forecasting tasks compared to traditional linear approaches. This research contributes actionable recommendations for marketing budget allocation, suggesting that Radio and TV should receive priority over Newspaper spending.

**Keywords:** Sales Prediction, Linear Regression, Random Forest, Advertising Analytics, Machine Learning, Marketing ROI, Predictive Modeling

## CHAPTER 1: INTRODUCTION

### 1.1 Background

In today's highly competitive business environment, organizations allocate substantial budgets across multiple advertising channels including television, radio, print media, and digital platforms. Understanding the precise relationship between advertising expenditure and sales revenue has become crucial for optimal budget allocation and maximizing return on investment. Traditional approaches to sales forecasting often relied on heuristic methods, managerial intuition, or simple trend analysis, which frequently led to inefficient resource allocation and missed revenue opportunities. However, the availability of granular advertising spend data combined with modern machine learning techniques now enables organizations to develop more sophisticated and accurate predictive models. This study leverages a classic advertising dataset to demonstrate how data-driven approaches can transform marketing decision-making from intuition-based to evidence-based strategies.

### 1.2 Problem Statement

Marketing managers face a critical and persistent challenge: determining exactly how much should be invested in each advertising channel to maximize sales performance. Without data-driven insights, budgets may be allocated inefficiently, leading to wasted expenditure on ineffective channels while underfunding channels that could generate substantial returns. This research addresses three fundamental questions. First, which advertising channel TV, Radio, or Newspaper has the greatest impact on sales when accounting for all channels simultaneously? Second, can machine learning models accurately predict sales based on advertising spend data with sufficient precision for practical decision-making? Third, does a non-linear ensemble method such as Random Forest outperform the traditional Linear Regression approach for this specific sales prediction task? Answering these questions provides both academic insights and practical guidance for marketing professionals.

### 1.3 Research Objectives

This study pursues several interconnected objectives. The primary objective is to develop and compare predictive models for sales forecasting using both Linear Regression and Random Forest algorithms. The secondary objective is to identify which advertising channels most strongly influence sales performance after controlling for the effects of other channels. The analytical objective involves evaluating model performance using multiple complementary metrics including Mean Absolute Error, Mean Squared Error, and the R-squared coefficient of determination. Finally, the visual objective is to create interpretable visualizations including correlation heatmaps, pairplots, actual-versus-predicted scatter plots, and residual diagnostic plots to facilitate intuitive understanding of the relationships between advertising variables and sales outcomes.

### 1.4 Scope and Limitations

This study focuses specifically on the classic Advertising dataset, which contains two hundred observations of advertising spending across three channels TV, Radio, and Newspaper—along with corresponding sales figures. The scope is limited to these three traditional media channels and does not include digital or social media advertising data. The analysis is cross-sectional rather than longitudinal, meaning it captures relationships at a single point in time without accounting for temporal dynamics such as seasonality, carryover effects, or advertising decay. The models assume certain statistical properties that may not fully hold in real-world applications. External factors including competitor actions, pricing changes, promotional activities, and broader economic conditions are not considered in this analysis. Despite these limitations, the findings provide valuable insights that can be extended to more complex real-world scenarios with appropriate caution.


## CHAPTER 2: LITERATURE REVIEW

### 2.1 Sales Forecasting in Marketing Analytics

Sales forecasting has been extensively studied in marketing literature over the past several decades. Traditional forecasting methods include moving averages, exponential smoothing techniques, and ARIMA models, which have been widely used in industry practice. More recently, machine learning approaches have gained significant prominence due to their ability to capture complex, non-linear relationships that traditional statistical methods often miss. Researchers have demonstrated that machine learning models can substantially outperform traditional methods when sufficient data is available and when relationships between variables are not strictly linear. The shift toward data-driven marketing has accelerated the adoption of these advanced analytical techniques in both academic research and industry applications.

### 2.2 Advertising Response Models

The relationship between advertising spending and sales response has been modeled using various functional forms in the marketing literature. Linear models assume constant returns to scale, meaning each additional dollar spent generates the same incremental sales regardless of the current spending level. S-shaped response models account for diminishing returns at high spending levels and threshold effects at low spending levels, reflecting the reality that very small advertising campaigns may have little impact while very large campaigns may saturate the market. Adstock models incorporate carryover effects, recognizing that advertising impact persists over multiple time periods rather than being limited to the immediate period of expenditure. Each modeling approach has its strengths and weaknesses, and the choice of model should be guided by the specific characteristics of the data and the business context.

### 2.3 Machine Learning for Sales Prediction

Several machine learning algorithms have been applied to sales prediction tasks with varying degrees of success. Linear Regression remains popular due to its interpretability and computational efficiency, making it an excellent baseline model. However, Linear Regression assumes linear relationships between predictors and the target variable, which may not hold in many real-world applications. Random Forest, an ensemble method that builds multiple decision trees and averages their predictions, handles non-linearity naturally and is robust to outliers and irrelevant features. Gradient Boosting methods, including XGBoost and LightGBM, often achieve state-of-the-art performance but may be prone to overfitting without careful hyperparameter tuning. Neural networks can capture extremely complex patterns but require large amounts of data and are often considered black boxes due to their lack of interpretability.

### 2.4 Related Work on the Advertising Dataset

Previous studies on the Advertising dataset have established Linear Regression as a standard baseline model, with numerous textbook examples and online tutorials demonstrating its application. However, limited research has explored ensemble methods on this specific dataset, and few studies have provided comprehensive comparative analyses that include both linear and non-linear approaches. This gap in the literature provides an opportunity for this research to contribute meaningful insights by systematically comparing Linear Regression and Random Forest on the same dataset using consistent evaluation metrics and visualization techniques.

## CHAPTER 3: METHODOLOGY

### 3.1 Research Framework

This study follows a structured research framework that begins with data loading and proceeds through cleaning, exploratory analysis, feature selection, train-test splitting, model training, prediction, and comprehensive evaluation. The framework ensures reproducibility and allows for systematic comparison between the two modeling approaches. Each stage of the framework builds upon the previous stage, creating a logical progression from raw data to actionable insights.

### 3.2 Dataset Description

The dataset used in this study contains two hundred observations with no missing values, making it ideal for model development and comparison. The TV advertising variable ranges from 0.7 to 296.4 with a mean of 147.04 and a standard deviation of 85.85, indicating substantial variation in TV spending across observations. The Radio variable ranges from 0.0 to 49.6 with a mean of 23.26 and a standard deviation of 14.85. The Newspaper variable ranges from 0.3 to 114.0 with a mean of 30.55 and a standard deviation of 21.78. The Sales target variable ranges from 1.6 to 27.0 with a mean of 14.02 and a standard deviation of 5.22, showing reasonable variation for predictive modeling.

### 3.3 Data Preprocessing

Several preprocessing steps were performed to prepare the data for analysis. First, an unnamed index column present in the raw data was removed as it served no analytical purpose. Second, missing values were checked and none were found, confirming data completeness. Third, duplicate records were identified and removed to ensure each observation contributed uniquely to the analysis. Fourth, features and target were separated, with TV, Radio, and Newspaper designated as independent variables and Sales as the dependent variable. No scaling or normalization was applied because the regression coefficients remain interpretable on the original scales and tree-based methods like Random Forest are invariant to monotonic transformations of features.

### 3.4 Exploratory Data Analysis

The correlation heatmap revealed that TV has the strongest correlation with Sales at 0.782, followed by Radio at 0.576, while Newspaper shows a weak correlation of only 0.228. This pattern suggests that TV and Radio are the primary drivers of sales, with Newspaper playing a minor role at best. The pairplot visualization confirmed these findings, showing a strong positive linear relationship between TV and Sales, a moderate positive relationship between Radio and Sales with some scatter, and a weak scattered relationship between Newspaper and Sales. These visual insights guided subsequent modeling decisions and interpretation of results.

### 3.5 Model Development

The dataset was split into training and testing sets using an 80-20 ratio with a random state of 42 to ensure reproducibility. The training set contained 160 samples used for model learning, while the testing set contained 40 samples reserved for final evaluation. The Linear Regression model was implemented using scikit-learn's LinearRegression class, which fits a linear equation to the training data by minimizing the sum of squared residuals. The Random Forest model was implemented using the RandomForestRegressor class with default parameters including one hundred decision trees in the ensemble. Both models were trained on the same training data and evaluated on the same testing data to ensure fair comparison.

### 3.6 Evaluation Metrics

Three complementary evaluation metrics were used to assess model performance. Mean Absolute Error measures the average absolute difference between predicted and actual sales, providing an interpretable measure of prediction error in the original units of sales. Mean Squared Error penalizes larger errors more heavily than smaller errors, making it sensitive to outliers and large prediction mistakes. The R-squared coefficient measures the proportion of variance in sales explained by the model, with values ranging from 0 to 1 where higher values indicate better fit. Together, these metrics provide a comprehensive picture of model performance from multiple perspectives.

## CHAPTER 4: RESULTS AND ANALYSIS

### 4.1 Linear Regression Results

The Linear Regression model demonstrated strong predictive performance on the testing data. The Mean Absolute Error was 1.461, meaning that on average, the model's predictions differed from actual sales by approximately 1.46 units. The Mean Squared Error was 3.174, indicating that larger prediction errors, while present, were not excessively large. Most importantly, the R-squared score reached 0.899, indicating that the Linear Regression model explains approximately 89.9 percent of the variance in sales based on advertising spend alone. This high R-squared value confirms that advertising spend is a powerful predictor of sales and that a linear relationship captures most of the systematic variation in the data.

The coefficient analysis revealed substantial differences in the impact of each advertising channel. TV advertising had a coefficient of 0.0447, meaning that each additional thousand dollars spent on TV advertising is associated with an increase of approximately 0.045 units in sales, holding other channels constant. Radio advertising had a coefficient of 0.1892, meaning that each additional thousand dollars spent on Radio advertising is associated with an increase of approximately 0.189 units in sales. Newspaper advertising had a coefficient of only 0.0028, indicating that changes in Newspaper spending have virtually no detectable association with sales after accounting for TV and Radio effects.

The actual versus predicted plot showed points clustered closely around the diagonal line, confirming that the model's predictions align well with actual sales values with no systematic overprediction or underprediction across the range of sales values. The residual plot displayed random scatter around the zero line with no clear pattern or evidence of heteroscedasticity, confirming that the Linear Regression model satisfies key statistical assumptions including independence of errors, constant variance, and approximate normality of residuals.

### 4.2 Random Forest Results

The Random Forest model substantially outperformed Linear Regression in predictive accuracy. The R-squared score reached 0.984, indicating that the Random Forest model explains approximately 98.4 percent of the variance in sales. This represents a 9.5 percentage point improvement over the Linear Regression baseline, demonstrating that ensemble methods can capture non-linear relationships and interaction effects that linear models necessarily miss. The improvement was consistent across all evaluation metrics, confirming that the Random Forest's superior performance is robust and meaningful.

### 4.3 Comparative Analysis

Comparing the two models directly, the Random Forest model achieved an R-squared score of 0.984 compared to 0.899 for Linear Regression, representing a relative improvement of approximately 9.5 percent. This improvement is both statistically meaningful and practically significant for business decision-making. The superior performance of Random Forest can be attributed to its ability to model non-linear relationships between advertising channels and sales, its robustness to the moderate correlations among predictor variables, and its capacity to capture interaction effects where the impact of one channel depends on spending levels in other channels.

### 4.4 Visualization Summary

Several visualizations enhanced understanding of the results. The correlation heatmap provided an intuitive overview of bivariate relationships, confirming that TV has the strongest individual correlation with sales. The pairplot showed the joint distributions of all variable pairs, revealing that the TV-sales relationship appears approximately linear while other relationships show more scatter. The actual versus predicted plots for both models visually confirmed their predictive performance, with the Random Forest points clustering more tightly around the diagonal. The residual plot for Linear Regression confirmed that model assumptions are reasonably satisfied, validating the use of Linear Regression as a baseline. The coefficient bar chart dramatically illustrated the dominance of Radio and TV over Newspaper in terms of marginal impact.

## CHAPTER 5: DISCUSSION

### 5.1 Interpretation of Key Findings

Several important findings emerge from this analysis. First, Radio advertising has the highest coefficient at 0.189 despite having a lower simple correlation with sales than TV. This seemingly paradoxical finding can be explained by the fact that correlation measures bivariate relationships while coefficients measure marginal effects after controlling for other variables. The higher coefficient for Radio suggests that at the margin, increasing Radio spending may generate higher returns than increasing TV spending, even though TV has a stronger overall association with sales. This distinction is crucial for budget allocation decisions where marginal returns rather than total correlations should guide resource allocation.

Second, Newspaper advertising shows a negligible coefficient of only 0.003, confirming that after accounting for TV and Radio spending, Newspaper contributes virtually nothing to explaining variation in sales. This finding suggests that organizations may be wasting resources on Newspaper advertising that could be more productively redirected to TV and Radio channels. Managers should consider reallocating Newspaper budgets to channels that demonstrate measurable impact on sales.

Third, the Random Forest model significantly outperforms Linear Regression with an R-squared improvement of 9.5 percentage points. This substantial improvement demonstrates that the relationship between advertising spend and sales is not purely linear. The Random Forest model captures non-linear effects, diminishing returns, and interaction effects that the linear model cannot represent. For practical forecasting applications, organizations should prefer ensemble methods like Random Forest when sufficient data is available and when prediction accuracy is the primary concern.

### 5.2 Practical Implications for Marketing Managers

The findings of this study have several practical implications for marketing managers and budget allocation decisions. First, organizations should prioritize Radio and TV advertising over Newspaper advertising based on the coefficient analysis showing substantially higher marginal returns for these channels. Second, organizations should consider implementing Random Forest models for sales forecasting rather than relying solely on linear approaches, as the improved accuracy can lead to better budget allocation decisions and higher returns on advertising investment. Third, the high R-squared values achieved by both models confirm that advertising spend data alone provides substantial predictive power for sales forecasting, suggesting that organizations need not necessarily incorporate complex external data to achieve useful predictions.

### 5.3 Comparison with Previous Research

The findings of this study align well with established marketing literature. The strong positive effect of TV advertising on sales has been consistently documented in numerous studies across multiple industries and time periods. The moderate positive effect of Radio advertising is also well-established, though the relative magnitude compared to TV varies across studies depending on product categories and market conditions. The declining effectiveness of print advertising including Newspapers has been widely noted in the digital age, and the negligible coefficient found in this study is consistent with this broader trend.

## CHAPTER 6: CONCLUSION AND FUTURE WORK

### 6.1 Summary of Findings

This study successfully achieved its objectives of developing and comparing predictive models for sales forecasting using advertising spend data. The Random Forest model achieved an R-squared score of 0.984, significantly outperforming the Linear Regression baseline R-squared of 0.899. Radio advertising demonstrated the highest marginal impact on sales with a coefficient of 0.189, followed by TV at 0.045, while Newspaper showed a negligible effect of only 0.003. The Linear Regression model satisfied key statistical assumptions as confirmed by residual analysis. Visualizations including correlation heatmaps, pairplots, actual-versus-predicted plots, and residual plots effectively communicated the relationships between variables and model performance. Together, these findings provide both academic insights into advertising effectiveness and practical guidance for marketing budget allocation.

### 6.2 Contribution to the Field

This research makes several contributions to the field of marketing analytics and sales prediction. First, it provides a systematic comparative benchmark of Linear Regression versus Random Forest on the classic Advertising dataset, establishing performance expectations for future studies. Second, it offers quantified estimates of advertising channel effectiveness that can serve as priors for Bayesian analyses or as reference points for industry comparisons. Third, it presents a reproducible methodology that can be extended to other datasets and contexts. Fourth, it demonstrates the practical value of ensemble methods for sales prediction, encouraging broader adoption of these techniques in industry applications.

### 6.3 Limitations

This study has several important limitations that should be acknowledged. The data is cross-sectional rather than longitudinal, meaning it cannot capture temporal dynamics including seasonality, advertising carryover effects, or decay of advertising impact over time. The dataset includes only three traditional media channels and excludes digital channels including social media, search advertising, and display advertising that now account for substantial portions of many organizations' marketing budgets. The analysis does not include external factors such as competitor actions, pricing changes, promotional activities, or economic conditions that may influence sales independently of advertising spend. The sample size of two hundred observations, while adequate for the models employed, is relatively small for more complex machine learning approaches.

### 6.4 Future Work

Several directions for future research emerge from this study. Time series analysis incorporating temporal data would enable modeling of seasonality, trend, and advertising carryover effects, potentially improving prediction accuracy further. Interaction effects between advertising channels could be explicitly modeled to determine whether TV and Radio have synergistic effects when used together. Additional machine learning algorithms including Gradient Boosting, XGBoost, and LightGBM could be evaluated and compared to Random Forest. Feature engineering including lag variables, rolling averages, and adstock transformations could capture temporal dynamics not present in the current cross-sectional analysis. External data integration including economic indicators, competitor spending estimates, and pricing information could account for factors beyond advertising that influence sales. Causal inference techniques including Double Machine Learning could help establish causality rather than mere correlation between advertising and sales. Finally, an optimization framework could be developed to determine optimal budget allocation across channels based on the predictive models, maximizing expected sales given budget constraints.

## REFERENCES

Kutner, M. H., Nachtsheim, C. J., and Neter, J. (2004). Applied Linear Regression Models. McGraw-Hill Irwin.

Breiman, L. (2001). Random Forests. Machine Learning, 45(1), pages 5 through 32.

Tellis, G. J. and Franses, P. H. (2006). Optimal Data Interval for Estimating Advertising Response. Marketing Science, 25(3), pages 217 through 229.

Hanssens, D. M., Parsons, L. J., and Schultz, R. L. (2001). Market Response Models: Econometric and Time Series Analysis. Kluwer Academic Publishers.

Pedregosa, F. and others (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, pages 2825 through 2830.

James, G., Witten, D., Hastie, T., and Tibshirani, R. (2013). An Introduction to Statistical Learning with Applications in R. Springer.
