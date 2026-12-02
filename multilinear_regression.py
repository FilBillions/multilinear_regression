import yfinance as yf
import pandas as pd
import numpy as np
import math
from datetime import date, timedelta
from scipy import stats
import plotly.express as px
import plotly.graph_objects as go
from sampler import Sampler
from ssxx_ssxy_calcs import SSxy_calculation, SSxx_calculation

np.set_printoptions(legacy='1.25')

#input symbols, start date, end date, and an optional dataframe
#first symbol is always the dependent variable Y
#the rest of the variables are independent variables X
class Multilinear_Regression():
    def __init__(self,
                 start = str(date.today() - timedelta(59)),
                 end = str(date.today() - timedelta(1)),
                 interval = '1d',
                 symbol_list=None,
                 sample_size=30,
                 sample=True,
                 optional_df=None,
                 in_loop=False):
        if optional_df is not None:
            self.df = optional_df.copy()
            self.symbol_list = symbol_list
            self.n_symbols = len(self.symbol_list)
        else:
            #Download the data from Yahoo Finance
            df = yf.download(symbol_list, start, end, interval = interval, multi_level_index=False, ignore_tz=True)
            self.df = df
            if isinstance(self.df.columns, pd.MultiIndex):
                self.df.columns = [' '.join(col).strip() for col in self.df.columns.values]
            self.symbol_list = symbol_list
            #count the number of symbols in the list
            self.n_symbols = len(self.symbol_list)
            #for every symbol in the list, create a new column in the datafram that its returns, and name the column after the symbol
            for symbol in self.symbol_list:
                self.df[f'{symbol}'] = np.log(self.df[f'Close {symbol}']).diff() # returns for each symbol
        #A number identifier to know what samples are being sampled
        if 'Observation' not in self.df.columns:
            self.df['Observation'] = np.arange(1, len(self.df) + 1)
        self.df.dropna(inplace = True)
        #Sample frome the given dataframe
        if sample:
            sampler = Sampler(self.df, sample_size=sample_size)
            self.df = sampler.sampled_df
            self.n = len(self.df)
            print(f'Number of Samples: {self.n}')
        #store arrays for each variable
        for i in range(self.n_symbols):
            setattr(self, f'{self.symbol_list[i]}_array', self.df[f'{self.symbol_list[i]}'])
        self.interval = interval
        self.n = len(self.df)
        #Preliminary Calculations
        #Mean of each variable and store the mean in a dictionary name:mean
        self.means = {}
        for i in range(self.n_symbols):
            setattr(self, f'mean_{self.symbol_list[i]}', self.df[f'{self.symbol_list[i]}'].mean()) # Xbar for each variable
            self.means[f'{self.symbol_list[i]}'] = getattr(self, f'mean_{self.symbol_list[i]}') #store in dict
        self.idx = self.df.index.get_loc(self.df.index[0])
        self.last_idx = len(self.df)
    #Store the SSxy and SSxx for each variable in a dictionary name:ssxy and ssxx
        self.ssxy = {}
        self.ssxx = {}
        for i in range(1, self.n_symbols): #we use 1 because 0 is our dependent variable Y
            ssxy = SSxy_calculation(getattr(self, f'{self.symbol_list[i]}_array'), getattr(self, f'{self.symbol_list[0]}_array'), self.last_idx)
            ssxx = SSxx_calculation(getattr(self, f'{self.symbol_list[i]}_array'), self.means[f'{self.symbol_list[i]}'], self.last_idx)
            setattr(self, f'ssxy_{self.symbol_list[i]}', ssxy)
            setattr(self, f'ssxx_{self.symbol_list[i]}', ssxx)
            self.ssxy[f'{self.symbol_list[i]}'] = ssxy
            self.ssxx[f'{self.symbol_list[i]}'] = ssxx
    #Calculate Slope Coefficients for each variable
        self.slopes = {}
        for i in range(1, self.n_symbols): #we use 1 because 0 is our dependent variable Y
            slope = SSxy_calculation(getattr(self, f'{self.symbol_list[i]}_array'), getattr(self, f'{self.symbol_list[0]}_array'), self.last_idx) / SSxx_calculation(getattr(self, f'{self.symbol_list[i]}_array'), self.means[f'{self.symbol_list[i]}'], self.last_idx)
            self.slopes[f'{self.symbol_list[i]}'] = slope
    #store the variances in a dictionary name:variance
        self.variances = {}
        for i in range(self.n_symbols):
            variance = SSxx_calculation(getattr(self, f'{self.symbol_list[i]}_array'), self.means[f'{self.symbol_list[i]}'], self.last_idx) / ((self.n) - 1)
            setattr(self, f'variance_{self.symbol_list[i]}', variance)
            self.variances[f'{self.symbol_list[i]}'] = variance
    #store the covariances in a dictionary name:covariance
        self.covariances = {}
        for i in range(1, self.n_symbols):
            covariance = SSxy_calculation(getattr(self, f'{self.symbol_list[i]}_array'), getattr(self, f'{self.symbol_list[0]}_array'), self.last_idx) / ((self.n) - 1)
            setattr(self, f'covariance_{self.symbol_list[i]}', covariance)
            self.covariances[f'{self.symbol_list[i]}'] = covariance
    #calculate the Y intercept: Y intercept = Ybar - sum(slope * Xbar)
        self.y_int = self.means[f'{self.symbol_list[0]}'] - sum([self.slopes[f'{self.symbol_list[i]}'] * self.means[f'{self.symbol_list[i]}'] for i in range(1, self.n_symbols)])
    #Use Y intercept and Slopes to calculate the predicted Y values for each sample -> Y Hat
        self.df['Predicted Y'] = self.y_int + sum([self.slopes[f'{self.symbol_list[i]}'] * getattr(self, f'{self.symbol_list[i]}_array') for i in range(1, self.n_symbols)])
    #Create a new column for residuals -> Y - Y Hat
        self.df['Residuals'] = self.df[f'{self.symbol_list[0]}'] - self.df['Predicted Y']
    #Squared resdiuals used for heteroscedasticity testing
        self.df['Squared Residuals'] = self.df['Residuals']**2
    #ANOVA Calculations
    #Were using a different SSR calculation that forces the x variables to be uncorrelated
    #we will change that once we add tests for correlation
        self.regression_df = self.n_symbols - 1 #The number of independent variables
        self.residual_df = self.n - self.regression_df - 1
        self.total_df = self.n - 1
        #SSR is the sum of the slope times ssxy - we will change this eventually
        self.ssr = sum([self.slopes[f'{self.symbol_list[i]}'] * self.ssxy[f'{self.symbol_list[i]}'] for i in range(1, self.n_symbols)])
        self.sst = sum([(self.df[f'{self.symbol_list[0]}'].iloc[i] - self.means[f'{self.symbol_list[0]}'])**2 for i in range(self.last_idx)])
        self.sse = self.sst - self.ssr
        self.sst_check = self.ssr + self.sse
        self.msr = self.ssr / self.regression_df
        self.mse = self.sse / self.residual_df
        self.F_statistic = self.msr / self.mse
    #Standard Error Calculations
        self.standard_error_of_estimate = math.sqrt(self.mse)
        self.standard_error_of_slope = {}
        for i in range(1, self.n_symbols):
            standard_error = self.standard_error_of_estimate / (math.sqrt(self.ssxx[f'{self.symbol_list[i]}']))
            setattr(self, f'standard_error_of_slope_{self.symbol_list[i]}', standard_error)
            self.standard_error_of_slope[f'{self.symbol_list[i]}'] = standard_error
        self.standard_error_of_intercept = self.standard_error_of_estimate * math.sqrt((1/self.n) + (sum([self.means[f'{self.symbol_list[i]}']**2 / self.ssxx[f'{self.symbol_list[i]}'] for i in range(1, self.n_symbols)])))
    #t statistic Calculations
        self.t_statistic = {}
        self.t_intercept = self.y_int / self.standard_error_of_intercept
        self.t_statistic['Intercept'] = self.t_intercept
        setattr(self, f't_statistic_Intercept', self.t_intercept)
        for i in range(1, self.n_symbols):
            t_stat = self.slopes[f'{self.symbol_list[i]}'] / self.standard_error_of_slope[f'{self.symbol_list[i]}']
            setattr(self, f't_statistic_{self.symbol_list[i]}', t_stat)
            self.t_statistic[f'{self.symbol_list[i]}'] = t_stat
    #P-value Calculations
        self.p_values = {}
        self.p_intercept = 2 * (1 - stats.t.cdf(abs(self.t_intercept), self.residual_df))
        self.p_values['Intercept'] = self.p_intercept
        for i in range(1, self.n_symbols):
            p_value = 2 * (1 - stats.t.cdf(abs(self.t_statistic[f'{self.symbol_list[i]}']), self.residual_df))
            self.p_values[f'{self.symbol_list[i]}'] = p_value
    #Confidence Interval Calculations
        self.confidence_intervals_lower = {}
        self.confidence_intervals_upper = {}
        self.confidence_intervals_lower['Intercept'] = self.y_int - (stats.t.ppf(1-((1-.95) / 2), self.residual_df) * self.standard_error_of_intercept)
        self.confidence_intervals_upper['Intercept'] = self.y_int + (stats.t.ppf(1-((1-.95) / 2), self.residual_df) * self.standard_error_of_intercept)
        for i in range(1, self.n_symbols):
            lower_level = self.slopes[f'{self.symbol_list[i]}'] - (stats.t.ppf(1-((1-.95) / 2), self.residual_df) * self.standard_error_of_slope[f'{self.symbol_list[i]}'])
            upper_level = self.slopes[f'{self.symbol_list[i]}'] + (stats.t.ppf(1-((1-.95) / 2), self.residual_df) * self.standard_error_of_slope[f'{self.symbol_list[i]}'])
            self.confidence_intervals_lower[f'{self.symbol_list[i]}'] = lower_level
            self.confidence_intervals_upper[f'{self.symbol_list[i]}'] = upper_level
    #R Squared Calculations
        self.multiple_r = math.sqrt(self.ssr / self.sst)
        self.r_squared = self.ssr / self.sst
        self.adjusted_r_squared = 1 - ((1 - self.r_squared) * ((self.n - 1) / (self.n - self.regression_df - 1)))
        self.standard_error_r = math.sqrt(self.mse)
        self.log_likelihood = -((self.n / 2) * (math.log(2 * math.pi))) - ((self.n / 2) * (math.log(self.mse))) - ((1 / (2 * self.mse)) * self.sse)
        self.aic = self.n * (math.log(self.sse / self.n)) + (2 * (self.regression_df + 1))
        self.bic = self.n * (math.log(self.sse / self.n)) + ((self.regression_df + 1) * math.log(self.n))
    #VIF calcs
        if not in_loop:
            self.vif_dict = {}
            for i in range(1, self.n_symbols):
                #create a new regression model with the ith variable as the dependent variable and the rest as independent variables
                vif_regression = Multilinear_Regression(symbol_list=[self.symbol_list[i]] + [self.symbol_list[j] for j in range(1, self.n_symbols) if j != i], sample=False, optional_df=self.df, in_loop=True)
                self.vif_dict[f'{self.symbol_list[i]}'] = 1 / (1 - vif_regression.r_squared)
    #BP Calcs
        self.bp_slopes = {}
        for i in range(1, self.n_symbols):
            bp_slope = SSxy_calculation(getattr(self, f'{self.symbol_list[i]}_array'), self.df['Squared Residuals'], self.last_idx) / SSxx_calculation(getattr(self, f'{self.symbol_list[i]}_array'), self.means[f'{self.symbol_list[i]}'], self.last_idx)
            self.bp_slopes[f'{self.symbol_list[i]}'] = bp_slope
        self.bp_intercept = self.df['Squared Residuals'].mean() - sum([self.bp_slopes[f'{self.symbol_list[i]}'] * self.means[f'{self.symbol_list[i]}'] for i in range(1, self.n_symbols)])
        self.bp_ssxy = {}
        for i in range(1, self.n_symbols):
            bp_ssxy = SSxy_calculation(getattr(self, f'{self.symbol_list[i]}_array'), self.df['Squared Residuals'], self.last_idx)
            self.bp_ssxy[f'{self.symbol_list[i]}'] = bp_ssxy
        self.bp_ssr = sum([self.bp_slopes[f'{self.symbol_list[i]}'] * self.bp_ssxy[f'{self.symbol_list[i]}'] for i in range(1, self.n_symbols)])
        self.bp_sst = sum([(self.df['Squared Residuals'].iloc[i] - self.df['Squared Residuals'].mean())**2 for i in range(self.last_idx)])
        self.bp_r_squared = self.bp_ssr / self.bp_sst
    #leverage
        if not in_loop:
            print("---------------------------------")
            print("Detected Leverage Points:")
            self.leverage_df = self.df.copy()
            self.leverage_df['Intercept'] = 1
            #intercept should be the first column
            self.leverage_df = self.leverage_df[['Intercept'] + [col for col in self.leverage_df.columns if col != 'Intercept']]
            #remove all the closes and highs
            for symbol in self.symbol_list:
                self.leverage_df.drop(columns=[f'Close {symbol}', f'High {symbol}', f'Low {symbol}', f'Open {symbol}', f'Close {symbol}', f'Volume {symbol}'], inplace=True)
            self.leverage_df.drop(columns=[f'{self.symbol_list[0]}', 'Predicted Y', 'Residuals', 'Squared Residuals'], inplace=True)
            self.leverage_obv = self.leverage_df['Observation']
            self.leverage_df.drop(columns=['Observation'], inplace=True)
            #multiply the transpose of leverage df by leverage df
            self.lev_matrix_df = self.leverage_df.T.dot(self.leverage_df)
            #take the inverse of the matrix
            self.lev_matrix_df = pd.DataFrame(np.linalg.inv(self.lev_matrix_df.values), index=self.lev_matrix_df.index, columns=self.lev_matrix_df.columns)
            #add back observations to the leverage df
            self.leverage_df = pd.concat([self.leverage_obv, self.leverage_df], axis=1)
            self.leverage_dict = {}
            for i in range(self.n):
                #multiply the vector of that observation by the leverage matrix
                leverage_vector = self.leverage_df.iloc[i, 1:].values.reshape(-1, 1)
                leverage_value = leverage_vector.T.dot(self.lev_matrix_df.values).dot(leverage_vector)
                self.leverage_dict[self.leverage_df.iloc[i, 0]] = leverage_value[0][0]
            self.df['Leverage'] = self.df['Observation'].map(self.leverage_dict)
            for i in range(self.n):
                if self.df['Leverage'].iloc[i] > (3 * ((self.regression_df + 1) / self.n)):
                    print(f"Observation {self.df['Observation'].iloc[i]} has high leverage: {round(self.df['Leverage'].iloc[i], 4)}")
    #studentized residuals
        if not in_loop:
            print("---------------------------------")
            print("Detected Outliers:")
            self.studentized_residuals_dict = {}
            iteration = 0
            #protection to make sure we dont infinitely loop
            if optional_df is not None:
                pass
            else:
                for i in range(self.n):
                    #drop the ith observation and create a new regression model
                    new_df = self.df.drop(self.df.index[i])
                    regression_dropped = Multilinear_Regression(symbol_list=self.symbol_list, sample=False, optional_df=new_df, in_loop=True)
                    #calculate the studentized residual for the dropped observation
                    studentized_residual = self.df['Residuals'].iloc[i] / (math.sqrt(regression_dropped.mse * (1 - self.df['Leverage'].iloc[i])))
                    self.studentized_residuals_dict[self.df['Observation'].iloc[i]] = studentized_residual
            self.df['Studentized Residuals'] = self.df['Observation'].map(self.studentized_residuals_dict)
            for i in range(self.n):
                if abs(self.df['Studentized Residuals'].iloc[i]) > 3:
                    print(f"Observation {self.df['Observation'].iloc[i]} has a high studentized residual: {round(self.df['Studentized Residuals'].iloc[i], 4)}")
        #Create presentation Dataframe
            self.presentation_df = pd.DataFrame(columns=['', 'Coefficent', 'Standard Error', 't Stat', 'P-value', 'Lower 95%', 'Upper 95%'])
            self.presentation_df[''] = ['Intercept'] + [f'{self.symbol_list[i]}' for i in range(1, self.n_symbols)]
            self.presentation_df['Coefficent'] = [self.y_int] + [self.slopes[f'{self.symbol_list[i]}'] for i in range(1, self.n_symbols)]
            self.presentation_df['Standard Error'] = [self.standard_error_of_intercept] + [self.standard_error_of_slope[f'{self.symbol_list[i]}'] for i in range(1, self.n_symbols)]
            self.presentation_df['t Stat'] = [self.t_statistic['Intercept']] + [self.t_statistic[f'{self.symbol_list[i]}'] for i in range(1, self.n_symbols)]
            self.presentation_df['P-value'] = [self.p_values['Intercept']] + [self.p_values[f'{self.symbol_list[i]}'] for i in range(1, self.n_symbols)]
            self.presentation_df['Lower 95%'] = [self.confidence_intervals_lower['Intercept']] + [self.confidence_intervals_lower[f'{self.symbol_list[i]}'] for i in range(1, self.n_symbols)]
            self.presentation_df['Upper 95%'] = [self.confidence_intervals_upper['Intercept']] + [self.confidence_intervals_upper[f'{self.symbol_list[i]}'] for i in range(1, self.n_symbols)]
            self.presentation_df['VIF'] = [''] + [self.vif_dict[f'{self.symbol_list[i]}'] for i in range(1, self.n_symbols)]
        #Create ANOVA Table
            self.anova_df = pd.DataFrame(columns=['', 'DF', 'SS', 'MS', 'F'])
            self.anova_df[''] = ['Regression', 'Residual', 'Total']
            self.anova_df['DF'] = [self.regression_df, self.residual_df, self.total_df]
            self.anova_df['SS'] = [self.ssr, self.sse, self.sst]
            self.anova_df['MS'] = [self.msr, self.mse, '']
            self.anova_df['F'] = [self.F_statistic, '', '']
        #Create R-Squared Table
            self.r_table_df = pd.DataFrame(columns=['', 'Value'])
            self.r_table_df[''] = ['Multiple R', 'R-Squared', 'Adjusted R-Squared', 'Standard Error', 'Log-Likelihood', 'AIC', 'BIC', 'Observations']
            self.r_table_df['Value'] = [self.multiple_r, self.r_squared, self.adjusted_r_squared, self.standard_error_r, self.log_likelihood, self.aic, self.bic, self.n]

    def res_vs_yhat_plot(self):
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=self.df['Predicted Y'], y=self.df['Residuals'], mode='markers', name='Data Points'))
        fig.add_trace(go.Scatter(x=self.df['Predicted Y'], y=[0]*len(self.df), mode='lines', name='Zero Line', line=dict(color='red', dash='dash')))
        fig.update_layout(title='Residuals vs Predicted Values',
                          xaxis_title='Predicted Values',
                          yaxis_title='Residuals',
                          showlegend=True,
                          width=800,
                          height=400)
        fig.show()

    def res_vs_x_plot(self):
        # each independent variable will have its own subplot
        for i in range(1, self.n_symbols):
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=self.df[f'{self.symbol_list[i]}'], y=self.df['Residuals'], mode='markers', name=f'{self.symbol_list[i]}'))
            fig.add_trace(go.Scatter(x=self.df[f'{self.symbol_list[i]}'], y=[0]*len(self.df), mode='lines', name='Zero Line', line=dict(color='red', dash='dash')))
            fig.update_layout(title=f'Residuals vs {self.symbol_list[i]}',
                          xaxis_title=f'{self.symbol_list[i]}',
                          yaxis_title='Residuals',
                          showlegend=True,
                          width=800,
                          height=400)
            fig.show()

    def return_coefficients(self, coeff=False, anova=False, r_table=False):
        if coeff == True:
            print("If P-value < 0.05, we can reject the null hypothesis that the coefficient is equal to 0")
            print("If P-value > 0.05, we cannot reject the null hypothesis that the coefficient is equal to 0")
            print("Coefficients:")
            for symbol in self.symbol_list[1:]:  # Skip the first symbol (intercept)
                if self.p_values.get(symbol, 1) > 0.05:
                    print(f"{symbol}'s Slope is not significantly different from 0")
            return self.presentation_df
        if anova == True:
            print("ANOVA Table:")
            return self.anova_df
        if r_table == True:
            print("R-Squared Table:")
            return self.r_table_df

    def ht_bp_test(self):
        #Breusch-Pagan Test for Homoscedasticity
        #run the initial regression
        #run a new model with the fitted residuals squared as the dependent variable against the regressors
        #test hypothesis
        #we have residuals^2 as the dependent variable, and the same X variables as the independent variables
        print("Breusch-Pagan Test for Homoscedasticity:")
        print("Null Hypothesis: There is no conditional heteroscedasticity, the regression's squared residuals are not correlated with the independent variables")
        print("Alternative Hypothesis: There is conditional heteroscedasticity, atleast one of independent variables is correlated with the squared residuals")
        bp_test_statistic = self.n * self.bp_r_squared
        bp_df = self.regression_df
        bp_critical_value = stats.chi2.ppf(1-0.05, bp_df)
        bp_p_value = 1 - stats.chi2.cdf(bp_test_statistic, bp_df)
        print('---------------------------------')
        print(f"Breusch-Pagan Test Statistic: {bp_test_statistic}")
        print(f"Breusch-Pagan Test DF: {bp_df}")
        print(f"Breusch-Pagan Test Critical Value: {bp_critical_value}")
        print(f"Breusch-Pagan Test P-Value: {bp_p_value}")
        print('---------------------------------')
        if bp_test_statistic > bp_critical_value:
            print("Reject the null hypothesis, there is conditional heteroscedasticity")
        else:
            print("Fail to reject the null hypothesis, there is no conditional heteroscedasticity")

    def scatterplot_matrix(self):
        #for each symbol in the list, create a scatterplot matrix of the returns
        fig = px.scatter_matrix(self.df, 
                                dimensions=self.symbol_list, 
                                title='Scatterplot Matrix of Returns',
                                )
        fig.update_traces(showupperhalf=False, diagonal_visible=False)
        fig.update_layout(width=800, height=800)
        fig.show()

    def qq_plot(self):
        fig = go.Figure()
        (theoretical_quantiles, sample_quantiles), (slope, intercept, _) = stats.probplot(
            self.df['Residuals'], dist="norm"
        )
        fig.add_trace(go.Scatter(
            x=theoretical_quantiles,
            y=sample_quantiles,
            mode='markers',
            name='Residuals',
        ))
        fig.add_trace(go.Scatter(
            x=theoretical_quantiles,
            y=slope * theoretical_quantiles + intercept,
            mode='lines',
            name='Normal reference line',
        ))
        fig.update_layout(title='QQ Plot of Residuals',
                          xaxis_title='Theoretical Quantiles',
                          yaxis_title='Sample Quantiles',
                          width=800,
                          height=400)
        fig.show()
        if self.df['Residuals'].skew() > .5 or self.df['Residuals'].skew() < -.5:
            print("The residuals are highly skewed, which may indicate that the model is not appropriate for the data")
            print("Consider transforming the dependent variable or using a different model")
            print(f"Skewness of Residuals: {round(self.df['Residuals'].skew(), 4)}")
        else:
            print("The residuals are not highly skewed, which is good!")

    def goodness_of_fit(self):
        #This function creates a Goodness of Fit table the includes all the variable combinations in the set
        #it is useful for determining which combinations of variables best represent the data
        self.goodness_of_fit_r2 = {}
        self.goodness_of_fit_adj_r2 = {}
        self.goodness_of_fit_aic = {}
        self.goodness_of_fit_bic = {}
        self.list_of_symbol_combinations = []
        for symbol in self.symbol_list[1:]:
            self.list_of_symbol_combinations.append([self.symbol_list[0], symbol])
        for i in range(2, self.n_symbols):
            for j in range(1, self.n_symbols):
                if j + i <= self.n_symbols:
                    self.list_of_symbol_combinations.append([self.symbol_list[0]] + [self.symbol_list[k] for k in range(j, j + i)])
        for symbol_combination in self.list_of_symbol_combinations:
            regression = Multilinear_Regression(symbol_list=symbol_combination, sample=False, optional_df=self.df, in_loop=True)
            self.goodness_of_fit_r2[f"{symbol_combination}"] = regression.r_squared
            self.goodness_of_fit_adj_r2[f"{symbol_combination}"] = regression.adjusted_r_squared
            self.goodness_of_fit_aic[f"{symbol_combination}"] = regression.aic
            self.goodness_of_fit_bic[f"{symbol_combination}"] = regression.bic
        goodness_of_fit_df = pd.DataFrame(columns=['Symbol Combination', 'R-Squared', 'Adjusted R-Squared', 'AIC', 'BIC'])
        goodness_of_fit_df['Symbol Combination'] = [f"{symbol_combination}" for symbol_combination in self.list_of_symbol_combinations]
        goodness_of_fit_df['R-Squared'] = [self.goodness_of_fit_r2[f"{symbol_combination}"] for symbol_combination in self.list_of_symbol_combinations]
        goodness_of_fit_df['Adjusted R-Squared'] = [self.goodness_of_fit_adj_r2[f"{symbol_combination}"] for symbol_combination in self.list_of_symbol_combinations]
        goodness_of_fit_df['AIC'] = [self.goodness_of_fit_aic[f"{symbol_combination}"] for symbol_combination in self.list_of_symbol_combinations]
        goodness_of_fit_df['BIC'] = [self.goodness_of_fit_bic[f"{symbol_combination}"] for symbol_combination in self.list_of_symbol_combinations]
        print("Goodness of Fit Table:")
        print("Key things to look for in the table:")
        print("- Highest R-Squared and Adjusted R-Squared values indicate a better fit")
        print("- Lowest AIC and BIC values indicate a better fit")
        print("- The magnitude of changes when adding a factor indicates the importance of that factor in explaining the dependent variable")
    #Line graphs of R-Squared, Adjusted R-Squared, AIC, and BIC for each combination of factors
    #AIC BIC metrics on the left axis and R-Squared and Adjusted R-Squared on the right axis
    #sort from lowest to highest BIC
        goodness_of_fit_df = goodness_of_fit_df.sort_values(by='BIC')
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=goodness_of_fit_df['Symbol Combination'], y=goodness_of_fit_df['R-Squared'], mode='lines+markers', name='R-Squared', yaxis='y2'))
        fig.add_trace(go.Scatter(x=goodness_of_fit_df['Symbol Combination'], y=goodness_of_fit_df['Adjusted R-Squared'], mode='lines+markers', name='Adjusted R-Squared', yaxis='y2'))
        fig.add_trace(go.Scatter(x=goodness_of_fit_df['Symbol Combination'], y=goodness_of_fit_df['AIC'], mode='lines+markers', name='AIC', yaxis='y1'))
        fig.add_trace(go.Scatter(x=goodness_of_fit_df['Symbol Combination'], y=goodness_of_fit_df['BIC'], mode='lines+markers', name='BIC', yaxis='y1'))
        fig.update_layout(title='Goodness of Fit Metrics for Each Combination of Factors',
                          xaxis_title='Symbol Combination',
                          yaxis=dict(title='AIC and BIC', side='left'),
                          yaxis2=dict(title='R-Squared and Adjusted R-Squared', overlaying='y', side='right'),
                          width=800,
                          height=400)
        fig.show()
        return goodness_of_fit_df

    def ht_restricted_model(self, restricted_symbol_list, los= 0.05):
        #This function performs a hypothesis test to determine if the restricted model is significantly different from the unrestricted model
        #The null hypothesis is that the restricted model is not significantly different from the unrestricted model
        #The alternative hypothesis is that the restricted model is significantly different from the unrestricted model
        #The test statistic is F = ((SSEr - SSEu) / (df_r - df_u)) / (SSEu / df_u)
        #Where SSEr is the sum of squares for the restricted model, SSEu is the sum of squares for the unrestricted model, df_r is the degrees of freedom for the restricted model, and df_u is the degrees of freedom for the unrestricted model
        #If F > F_critical, we reject the null hypothesis and conclude that the restricted model is significantly different from the unrestricted model
        #If F < F_critical, we fail to reject the null hypothesis and conclude that the restricted model is not significantly different from the unrestricted model
        unrestricted_model = self
        restricted_model = Multilinear_Regression(symbol_list=restricted_symbol_list, sample=False, optional_df=self.df, in_loop=True)
        SSEr = restricted_model.sse
        SSEu = unrestricted_model.sse
        k_r = restricted_model.regression_df
        k_u = unrestricted_model.regression_df
        F_statistic = ((SSEr - SSEu) / (k_u - k_r)) / (SSEu / (unrestricted_model.n - k_u - 1))
        F_critical = stats.f.ppf(1 - los, k_u - k_r, unrestricted_model.n - k_u - 1)
        print("Hypothesis Test for Restricted Model:")
        print("Tests whether the restricted model is significantly different from the unrestricted model")
        print("Null Hypothesis: Factors excluded from the restricted model have a slope of 0")
        print("Alternative Hypothesis: Atleast one of the excluded factors from the restricted model has a slope not equal to 0")
        print('---------------------------------')
        print(f'Critical Value: {round(F_critical, 4)}')
        print(f'F-Statistic: {round(F_statistic, 4)}')
        print('---------------------------------')
        if F_statistic > F_critical:
            print("Reject the null hypothesis, atleast one of the excluded factors from the restricted model has a slope not equal to 0")
        else:
            print("Fail to reject the null hypothesis, all excluded factors from the restricted model have a slope of 0")
        #Comparison ANOVA Table
        comparison_anova_df = pd.DataFrame(columns=['Source', 'Factors', 'Degrees of Freedom', 'SSE', 'MSE'])
        comparison_anova_df['Source'] = ['Restricted Model', 'Unrestricted Model']
        comparison_anova_df['Factors'] = [restricted_model.symbol_list, unrestricted_model.symbol_list]
        comparison_anova_df['Degrees of Freedom'] = [restricted_model.n - k_r - 1, unrestricted_model.n - k_u - 1]
        comparison_anova_df['SSE'] = [restricted_model.sse, unrestricted_model.sse]
        comparison_anova_df['MSE'] = [restricted_model.mse, unrestricted_model.mse]
        return comparison_anova_df

    def ht_general_linear_f_test(self, los=0.05):
        #null hypothesis: all slopes are equal to 0
        #alternative hypothesis: atleast one slope is not equal to 0
        general_linear_f_statistic = self.msr / self.mse
        general_linear_f_critical = stats.f.ppf(1 - los, self.regression_df, self.residual_df)
        print("General Linear F-Test:")
        print("Tests whether atleast one of the slopes is not equal to 0")
        print("Null Hypothesis: All slopes are equal to 0")
        print("Alternative Hypothesis: Atleast one slope is not equal to 0")
        print('---------------------------------')
        print(f'Critical Value: {round(general_linear_f_critical, 4)}')
        print(f'F-Statistic: {round(general_linear_f_statistic, 4)}')
        print('---------------------------------')
        if general_linear_f_statistic > general_linear_f_critical:
            print("Reject the null hypothesis, atleast one slope is not equal to 0")
        else:
            print("Fail to reject the null hypothesis, all slopes are equal to 0")