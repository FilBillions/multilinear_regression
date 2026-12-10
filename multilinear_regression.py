import os

import yfinance as yf
import pandas as pd
import numpy as np
import math
from datetime import date, timedelta
from scipy import stats
import plotly.express as px
import plotly.graph_objects as go
from sampler import Sampler
from pathlib import Path
from itertools import combinations
from statsmodels.tsa.adfvalues import mackinnoncrit
from scipy.stats import t
from ssxx_ssxy_calcs import SSxy_calculation, SSxx_calculation

np.set_printoptions(legacy='1.25')

#input symbols, start date, end date, and an optional dataframe
#first symbol is always the dependent variable Y
#the rest of the variables are independent variables X
class Multilinear_Regression():
    def __init__(self,
                 dataframe = None,
                 interval = '1d',
                 sample_size=30,
                 sample=True,
                 in_loop=False,
                 AR=False,
                 lag=[],
                 p_value=0.05):
        #check if dataframe.csv is in the current directory, if not error
        if dataframe is None and not os.path.exists('dataframe.csv'):
            raise ValueError("Dataframe is None and dataframe.csv does not exist. Please provide a valid dataframe or create a dataframe.csv file.")
        #if dataframe is not None, use that dataframe, else use the dataframe.csv file
        if dataframe is not None:
            self.df = dataframe.copy()
            #map every coulumn name to header list, except DATE, date is the index
            header_list = []
            for col in self.df.columns:
                if col != 'Date':
                    header_list.append(col)
            self.header_list = header_list
        else:
            self.df = pd.read_csv('dataframe.csv', index_col=0, parse_dates=True)
            self.clean_df = self.df.copy()
            #map every coulumn name to header list, except DATE, date is the index
            header_list = []
            for col in self.df.columns:
                if col != 'Date':
                    header_list.append(col)
            self.header_list = header_list
            print('Log:')
        if AR is True:
            #if using AR make sure to only input one array into it
            if len(lag) == 0:
                lag = [1]  # default lag of 1 if none provided
            self.lag = lag
            self.lagged_dfs = {}
            print(f"Autoregressive mode enabled. Header: {self.header_list[0]} for lags {lag}")
            #if there are more than one columns in the dataframe, cut it down so only the first column remains
            if self.df.shape[1] > 1:
                self.df = self.df[[self.header_list[0]]]
            #also wipe the header list so it only contains the first column
            header_list = [self.header_list[0]]
            self.header_list = header_list
            #Create lagged columns for each variable
            for l in self.lag:
                lagged_df = self.df.shift(l)
                self.lagged_dfs[l] = lagged_df
                for col in self.header_list:
                    self.df[f'{col}_lag{l}'] = lagged_df[col]
                    setattr(self, f'{col}_lag{l}', lagged_df[col])
            for col in self.df.columns:
                if col != 'Date' and col != self.header_list[0]:
                    header_list.append(col)
            #Take the difference between the dependent variable and each lagged independent variable and store it in a new column
            self.autocorrelation_n = len(self.df)
            self.df.dropna(inplace=True)
            for header in self.header_list[1:]:
                self.df[f'{self.header_list[0]}_diff_{header}'] = self.df[self.header_list[0]] - self.df[header]
        #The dependent variable is always the first symbol in the list
        self.dependent_variable = self.header_list[0]
        self.p_value = p_value
        self.AR = AR
        self.n_symbols = len(self.header_list)
        self.df.index = pd.to_datetime(self.df.index)
        #A number identifier to know what samples are being sampled
        if 'Observation' not in self.df.columns:
            self.df['Observation'] = np.arange(1, len(self.df) + 1)
        self.df.dropna(inplace = True)
        #Sample frome the given dataframe
        self.time_series_df = self.df.copy()
        if sample and AR is False:
            sampler = Sampler(self.df, sample_size=sample_size)
            self.df = sampler.sampled_df
            self.n = len(self.df)
            print(f'Number of Samples: {self.n}')
        #store arrays for each variable
        for i in range(self.n_symbols):
            setattr(self, f'{self.header_list[i]}_array', self.df[f'{self.header_list[i]}'])
        self.interval = interval
        self.n = len(self.df)
        #Preliminary Calculations
        #Mean of each variable and store the mean in a dictionary name:mean
        self.means = {}
        for i in range(self.n_symbols):
            setattr(self, f'mean_{self.header_list[i]}', self.df[f'{self.header_list[i]}'].mean()) # Xbar for each variable
            self.means[f'{self.header_list[i]}'] = getattr(self, f'mean_{self.header_list[i]}') #store in dict
        self.idx = self.df.index.get_loc(self.df.index[0])
        self.last_idx = len(self.df)
    #Store centered cross-products for independent variables in a matrix | Math Checked 12.3.26
        independent_variables = self.header_list[1:]
        self.ssxy_matrix_df = pd.DataFrame(index=independent_variables, columns=independent_variables, dtype=float)
        self.ssxy = {}
        for left, right in combinations(independent_variables, 2):
            ssxy = SSxy_calculation(self.df[left], self.df[right], self.n)
            self.ssxy[(left, right)] = ssxy
            self.ssxy_matrix_df.loc[left, right] = ssxy
            self.ssxy_matrix_df.loc[right, left] = ssxy
        for variable in independent_variables:
            self.ssxy[(self.dependent_variable, variable)] = SSxy_calculation(self.df[self.dependent_variable], self.df[variable], self.n)
        self.ssxx = {}
        for variable in independent_variables:
            ssxx = SSxx_calculation(self.df[variable], self.means[variable], self.n)
            self.ssxy_matrix_df.loc[variable, variable] = ssxx
            self.ssxx[variable] = ssxx
    #Solve for the joint slope coefficients: inverse(XX) multiplied by XY
        self.ssxy_y_matrix_df = pd.DataFrame({self.dependent_variable: [self.ssxy[(self.dependent_variable, variable)] for variable in independent_variables]},index=independent_variables)
        slope_values = np.linalg.inv(self.ssxy_matrix_df.to_numpy()).dot(
            self.ssxy_y_matrix_df[self.dependent_variable].to_numpy())
        self.slopes = dict(zip(independent_variables, slope_values))
    #store the variances in a dictionary name:variance
        self.variances = {}
        for i in range(self.n_symbols):
            variance = SSxx_calculation(getattr(self, f'{self.header_list[i]}_array'), self.means[f'{self.header_list[i]}'], self.last_idx) / ((self.n) - 1)
            setattr(self, f'variance_{self.header_list[i]}', variance)
            self.variances[f'{self.header_list[i]}'] = variance
    #store the covariances in a dictionary name:covariance
        self.covariances = {}
        for i in range(1, self.n_symbols):
            covariance = SSxy_calculation(getattr(self, f'{self.header_list[i]}_array'), getattr(self, f'{self.header_list[0]}_array'), self.last_idx) / ((self.n) - 1)
            setattr(self, f'covariance_{self.header_list[i]}', covariance)
            self.covariances[f'{self.header_list[i]}'] = covariance
    #calculate the Y intercept: Y intercept = Ybar - sum(slope * Xbar)
        self.y_int = self.means[f'{self.header_list[0]}'] - sum([self.slopes[f'{self.header_list[i]}'] * self.means[f'{self.header_list[i]}'] for i in range(1, self.n_symbols)])
    #Use Y intercept and Slopes to calculate the predicted Y values for each sample -> Y Hat
        self.df['Predicted Y'] = self.y_int + sum([self.slopes[f'{self.header_list[i]}'] * getattr(self, f'{self.header_list[i]}_array') for i in range(1, self.n_symbols)])
    #Create a new column for residuals -> Y - Y Hat
        self.df['Residuals'] = self.df[f'{self.header_list[0]}'] - self.df['Predicted Y']
    #Squared resdiuals used for heteroscedasticity testing
        self.df['Squared Residuals'] = self.df['Residuals']**2
    #ANOVA Calculations | Math Checked 12.3.26
        self.regression_df = self.n_symbols - 1 #The number of independent variables
        self.residual_df = self.n - self.regression_df - 1
        self.total_df = self.n - 1
        self.ssr = sum([(self.df['Predicted Y'].iloc[i] - self.means[f'{self.header_list[0]}'])**2 for i in range(self.last_idx)])
        self.sse = sum([(self.df['Residuals'].iloc[i])**2 for i in range(self.last_idx)])
        self.sst = self.ssr + self.sse
        self.msr = self.ssr / self.regression_df
        self.mse = self.sse / self.residual_df
        self.F_statistic = self.msr / self.mse
    #Standard Error Calculations | Math Checked 12.3.26
        self.standard_error_of_estimate = math.sqrt(self.mse)
        self.standard_error_of_slope = {}
        for i in range(1, self.n_symbols):
            standard_error = self.standard_error_of_estimate / (math.sqrt(self.ssxx[f'{self.header_list[i]}']))
            setattr(self, f'standard_error_of_slope_{self.header_list[i]}', standard_error)
            self.standard_error_of_slope[f'{self.header_list[i]}'] = standard_error
        self.standard_error_of_intercept = self.standard_error_of_estimate * math.sqrt((1/self.n) + (sum([self.means[f'{self.header_list[i]}']**2 / self.ssxx[f'{self.header_list[i]}'] for i in range(1, self.n_symbols)])))
    #t statistic Calculations | Math Checked 12.3.26
        self.t_statistic = {}
        self.t_intercept = self.y_int / self.standard_error_of_intercept
        self.t_statistic['Intercept'] = self.t_intercept
        setattr(self, f't_statistic_Intercept', self.t_intercept)
        for i in range(1, self.n_symbols):
            t_stat = self.slopes[f'{self.header_list[i]}'] / self.standard_error_of_slope[f'{self.header_list[i]}']
            setattr(self, f't_statistic_{self.header_list[i]}', t_stat)
            self.t_statistic[f'{self.header_list[i]}'] = t_stat
    #P-value Calculations | Good 12.3.26
        self.p_values = {}
        self.p_intercept = 2 * (1 - stats.t.cdf(abs(self.t_intercept), self.residual_df))
        self.p_values['Intercept'] = self.p_intercept
        for i in range(1, self.n_symbols):
            p_value = 2 * (1 - stats.t.cdf(abs(self.t_statistic[f'{self.header_list[i]}']), self.residual_df))
            self.p_values[f'{self.header_list[i]}'] = p_value
    #Confidence Interval Calculations | Good 12.3.26
        self.confidence_intervals_lower = {}
        self.confidence_intervals_upper = {}
        self.confidence_intervals_lower['Intercept'] = self.y_int - (stats.t.ppf(1-((1-.95) / 2), self.residual_df) * self.standard_error_of_intercept)
        self.confidence_intervals_upper['Intercept'] = self.y_int + (stats.t.ppf(1-((1-.95) / 2), self.residual_df) * self.standard_error_of_intercept)
        for i in range(1, self.n_symbols):
            lower_level = self.slopes[f'{self.header_list[i]}'] - (stats.t.ppf(1-((1-.95) / 2), self.residual_df) * self.standard_error_of_slope[f'{self.header_list[i]}'])
            upper_level = self.slopes[f'{self.header_list[i]}'] + (stats.t.ppf(1-((1-.95) / 2), self.residual_df) * self.standard_error_of_slope[f'{self.header_list[i]}'])
            self.confidence_intervals_lower[f'{self.header_list[i]}'] = lower_level
            self.confidence_intervals_upper[f'{self.header_list[i]}'] = upper_level
    #R Squared Calculations | Good 12.3.26
        self.multiple_r = math.sqrt(self.ssr / self.sst)
        self.r_squared = self.ssr / self.sst
        self.adjusted_r_squared = 1 - ((1 - self.r_squared) * ((self.n - 1) / (self.n - self.regression_df - 1)))
        self.standard_error_r = math.sqrt(self.mse)
        self.log_likelihood = -((self.n / 2) * (math.log(2 * math.pi))) - ((self.n / 2) * (math.log(self.mse))) - ((1 / (2 * self.mse)) * self.sse)
        self.aic = self.n * (math.log(self.sse / self.n)) + (2 * (self.regression_df + 1))
        self.bic = self.n * (math.log(self.sse / self.n)) + ((self.regression_df + 1) * math.log(self.n))
    #BP Calcs | Might have to be recalculated using matrices
        self.bp_slopes = {}
        for i in range(1, self.n_symbols):
            bp_slope = SSxy_calculation(getattr(self, f'{self.header_list[i]}_array'), self.df['Squared Residuals'], self.last_idx) / SSxx_calculation(getattr(self, f'{self.header_list[i]}_array'), self.means[f'{self.header_list[i]}'], self.last_idx)
            self.bp_slopes[f'{self.header_list[i]}'] = bp_slope
        self.bp_intercept = self.df['Squared Residuals'].mean() - sum([self.bp_slopes[f'{self.header_list[i]}'] * self.means[f'{self.header_list[i]}'] for i in range(1, self.n_symbols)])
        self.bp_ssxy = {}
        for i in range(1, self.n_symbols):
            bp_ssxy = SSxy_calculation(getattr(self, f'{self.header_list[i]}_array'), self.df['Squared Residuals'], self.last_idx)
            self.bp_ssxy[f'{self.header_list[i]}'] = bp_ssxy
        self.bp_ssr = sum([self.bp_slopes[f'{self.header_list[i]}'] * self.bp_ssxy[f'{self.header_list[i]}'] for i in range(1, self.n_symbols)])
        self.bp_sst = sum([(self.df['Squared Residuals'].iloc[i] - self.df['Squared Residuals'].mean())**2 for i in range(self.last_idx)])
        self.bp_r_squared = self.bp_ssr / self.bp_sst
    #------
    #Calculations that we do not want to happen in a LOOP
    #------
    #VIF calcs | Checked 12.3.26. Good
        if not in_loop and AR is False:
            self.vif_dict = {}
            for i in range(1, self.n_symbols):
                #create a new dataframe with the independent variable as the dependent variable and the rest of the independent variables as the independent variables
                vif_df = self.df[[f'{self.header_list[i]}'] + [f'{self.header_list[j]}' for j in range(1, self.n_symbols) if j != i]]
                vif_regression = Multilinear_Regression(dataframe=vif_df, sample=False, in_loop=True)
                self.vif_dict[f'{self.header_list[i]}'] = 1 / (1 - vif_regression.r_squared)
    #Leverage | Good 12.3.26
            self.leverage_df = self.df.copy()
            self.leverage_obv = self.leverage_df['Observation']
            #remove all columns that are not independent variables based on whats in the symbol list, and keep intercept in the front
            self.leverage_df = self.leverage_df[[col for col in self.leverage_df.columns if col in self.header_list[1:]]]
            self.leverage_df.insert(0, 'Intercept', 1)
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
            leverage_threshold = 3 * ((self.regression_df + 1) / self.n)
            high_leverage_mask = self.df['Leverage'] > leverage_threshold
            if high_leverage_mask.any():
                print("---------------------------------")
                print("Detected Leverage Points:")
                for _, leverage_point in self.df.loc[high_leverage_mask, ['Observation', 'Leverage']].iterrows():
                    print(f"Observation {leverage_point['Observation']} has high leverage: {round(leverage_point['Leverage'], 4)}")
            else:
                print("No leverage values exceeded the threshold.")
    #studentized residuals | Good 12.3.26
            self.studentized_residuals_dict = {}
            #protection to make sure we dont infinitely loop
            self.student_df_prep = self.df.copy()
            self.student_df_prep = self.student_df_prep[[col for col in self.student_df_prep.columns if col in self.header_list[0:]]]
            for i in range(0, self.n):
                #drop the ith observation and create a new regression model
                new_df = self.student_df_prep.drop(self.df.index[i])
                regression_dropped = Multilinear_Regression(dataframe=new_df, sample=False, in_loop=True)
                #calculate the studentized residual for the dropped observation
                studentized_residual = self.df['Residuals'].iloc[i] / (math.sqrt(regression_dropped.mse * (1 - self.df['Leverage'].iloc[i])))
                self.studentized_residuals_dict[self.df['Observation'].iloc[i]] = studentized_residual
            self.df['Studentized Residuals'] = self.df['Observation'].map(self.studentized_residuals_dict)
            outlier_mask = self.df['Studentized Residuals'].abs() > 3
            print("---------------------------------")
            if outlier_mask.any():
                print("Detected Outliers:")
                for _, outlier in self.df.loc[outlier_mask, ['Observation', 'Studentized Residuals']].iterrows():
                    print(f"Observation {outlier['Observation']} has a high studentized residual: {round(outlier['Studentized Residuals'], 4)}")
            else:
                print("No studentized residuals exceeded 3 in absolute value.")
    #Dickey-Fuller test for stationarity for MLRs prior to fitting the model
            print("---------------------------------")
            self.dfull_slopes = {}
            self.dfull_standard_error_slopes = {}
            for header in self.header_list:
                time_series_df = pd.DataFrame(self.time_series_df[header])
                time_series = Multilinear_Regression(dataframe=time_series_df, AR=True)
                self.dfull_slopes[header] = time_series.slopes[time_series.header_list[1]]
                self.dfull_standard_error_slopes[header] = time_series.standard_error_of_slope[time_series.header_list[1]]
    #DF tests when we are just checking for stationarity in a generic AR model
    #Section of code we want to run not in a loop but for a simple AR model
        if not in_loop and AR is True:
            #for a simple AR1 model, the slope is just the lag 1 coefficient
            self.dfull_slopes = {}
            self.dfull_slopes[self.header_list[0]] = self.slopes[self.header_list[1]]
            self.dfull_standard_error_slopes = {}
            self.dfull_standard_error_slopes[self.header_list[0]] = self.standard_error_of_slope[self.header_list[1]]

    #Autocorrelations if we are in AR mode
        if AR is True:
            self.autocorrelations = {}
            self.ac_numerators = {}
            self.ac_df = pd.DataFrame(self.df['Residuals'])
            self.ac_denominator = SSxx_calculation(self.df['Residuals'], 0, self.last_idx)
            #we need to lag the residuals
            for l in range(1, self.n):
                ac_lagged_df = self.ac_df['Residuals'].shift(l)
                self.ac_df[f'Lag_{l}'] = ac_lagged_df
                self.ac_df.dropna(inplace=True)
                self.ac_last_idx = len(self.ac_df)
                self.ac_numerator = SSxy_calculation(self.ac_df['Residuals'], self.ac_df[f'Lag_{l}'], self.ac_last_idx, mean1=0, mean2=0)
                self.autocorrelations[l] = self.ac_numerator / self.ac_denominator
                #reset ac_df to only residuals for the next lag
                self.ac_df = pd.DataFrame(self.df['Residuals'])
            self.ac_standard_error = 1 / math.sqrt(self.n)
            self.ac_critical_value = t.ppf(1 - self.p_value / 2, self.n - 2)
            self.ac_t_stats = {}
            for l in range(1, self.n):
                self.ac_t_stats[l] = self.autocorrelations[l] / self.ac_standard_error
            self.ac_table = pd.DataFrame(columns=['Lag', 'Autocorrelation', 'Standard Error', 'T Statistic'])
            self.ac_table['Lag'] = list(self.ac_t_stats.keys())
            self.ac_table['Autocorrelation'] = list(self.autocorrelations.values())[0:]
            self.ac_table['Standard Error'] = [self.ac_standard_error for _ in range(1, self.n)]
            self.ac_table['T Statistic'] = list(self.ac_t_stats.values())
            #highlight autocorrelations that are statistically significant
    #Create presentation Dataframe
        self.presentation_df = pd.DataFrame(columns=['', 'Coefficent', 'Standard Error', 't Stat', 'P-value', 'Lower 95%', 'Upper 95%'])
        self.presentation_df[''] = ['Intercept'] + [f'{self.header_list[i]}' for i in range(1, self.n_symbols)]
        self.presentation_df['Coefficent'] = [self.y_int] + [self.slopes[f'{self.header_list[i]}'] for i in range(1, self.n_symbols)]
        self.presentation_df['Standard Error'] = [self.standard_error_of_intercept] + [self.standard_error_of_slope[f'{self.header_list[i]}'] for i in range(1, self.n_symbols)]
        self.presentation_df['t Stat'] = [self.t_statistic['Intercept']] + [self.t_statistic[f'{self.header_list[i]}'] for i in range(1, self.n_symbols)]
        self.presentation_df['P-value'] = [self.p_values['Intercept']] + [self.p_values[f'{self.header_list[i]}'] for i in range(1, self.n_symbols)]
        self.presentation_df['Lower 95%'] = [self.confidence_intervals_lower['Intercept']] + [self.confidence_intervals_lower[f'{self.header_list[i]}'] for i in range(1, self.n_symbols)]
        self.presentation_df['Upper 95%'] = [self.confidence_intervals_upper['Intercept']] + [self.confidence_intervals_upper[f'{self.header_list[i]}'] for i in range(1, self.n_symbols)]
        if hasattr(self, 'vif_dict'):
            self.presentation_df['VIF'] = [''] + [self.vif_dict[f'{self.header_list[i]}'] for i in range(1, self.n_symbols)]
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

    def residuals_chart(self):
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=self.df.index, y=self.df['Residuals'], mode='lines+markers', name='Residuals'))
        fig.add_trace(go.Scatter(x=self.df.index, y=[0]*len(self.df), mode='lines', name='Zero Line', line=dict(color='red', dash='dash')))
        fig.update_layout(title='Residuals Chart',
                          xaxis_title='Observation',
                          yaxis_title='Residuals',
                          showlegend=True,
                          width=800,
                          height=400)
        fig.show()
    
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
            fig.add_trace(go.Scatter(x=self.df[f'{self.header_list[i]}'], y=self.df['Residuals'], mode='markers', name=f'{self.header_list[i]}'))
            fig.add_trace(go.Scatter(x=self.df[f'{self.header_list[i]}'], y=[0]*len(self.df), mode='lines', name='Zero Line', line=dict(color='red', dash='dash')))
            fig.update_layout(title=f'Residuals vs {self.header_list[i]}',
                          xaxis_title=f'{self.header_list[i]}',
                          yaxis_title='Residuals',
                          showlegend=True,
                          width=800,
                          height=400)
            fig.show()

    def return_coefficients(self, coeff=False, anova=False, r_table=False, ac=False):
        if coeff == True:
            print("If P-value < 0.05, we can reject the null hypothesis that the coefficient is equal to 0")
            print("If P-value > 0.05, we cannot reject the null hypothesis that the coefficient is equal to 0")
            print("Coefficients:")
            print("---------------------------------")
            for symbol in self.header_list[0:]:
                if self.p_values.get(symbol, 1) > 0.05:
                    if symbol is self.header_list[0]:
                        print(f"The Intercept is not significantly different from 0")
                    else:
                        print(f"{symbol}'s Coefficient is not significantly different from 0")
            return self.presentation_df
        if anova == True:
            print("ANOVA Table:")
            return self.anova_df
        if r_table == True:
            print("R-Squared Table:")
            return self.r_table_df
        if ac == True:
            if not hasattr(self, 'ac_t_stats'):
                print("Autocorrelation t-statistics not computed")
                return
            else:
                for l in range(1, self.n):
                    if abs(self.ac_t_stats[l]) > stats.t.ppf(1 - self.p_value / 2, self.n - 2):
                        print(f"Lag {l} autocorrelation is statistically significantly different from zero")
                print("Autocorrelation Table:")
                return self.ac_table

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
                                dimensions=self.header_list, 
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
        independent_symbols = self.header_list[1:]
        self.list_of_symbol_combinations = [
            [self.dependent_variable] + list(symbol_subset)
            for subset_size in range(1, len(independent_symbols) + 1)
            for symbol_subset in combinations(independent_symbols, subset_size)
        ]
        for symbol_combination in self.list_of_symbol_combinations:
            regression = Multilinear_Regression(
                dataframe=self.df[symbol_combination],
                sample=False,
                in_loop=True,
            )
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
        restricted_model = Multilinear_Regression(
            dataframe=self.df[restricted_symbol_list],
            sample=False,
            in_loop=True,
        )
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
        comparison_anova_df['Factors'] = [restricted_model.header_list, unrestricted_model.header_list]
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

    def time_series_plot(self):
        if self.AR is True:
            header = self.header_list[0]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=self.time_series_df.index, y=self.time_series_df[header], mode='lines', name=header))
            fig.update_layout(title=f'Time Series Plot for {header}', xaxis_title='Time', yaxis_title=header)
            fig.show()
        else:
            for header in self.header_list:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=self.time_series_df.index, y=self.time_series_df[header], mode='lines', name=header))
                fig.update_layout(title=f'Time Series Plot for {header}', xaxis_title='Time', yaxis_title=header)
                fig.show()

    def dicky_fuller_test(self):
        dfull_test_statistics_dict = {}
        dfull_critical_dict = {}
        dfull_conclusion_dict = {}
        if self.AR is True:
            slope_minus_1 = self.dfull_slopes[self.header_list[0]] - 1
            dfull_test_statistic = slope_minus_1 / self.dfull_standard_error_slopes[self.header_list[0]]
            dfull_critical = mackinnoncrit(N=1, regression='c', nobs=self.n)[1]
            dfull_test_statistics_dict[self.header_list[0]] = dfull_test_statistic
            dfull_critical_dict[self.header_list[0]] = dfull_critical
            dfull_conclusion_dict[self.header_list[0]] = 'Stationary' if dfull_test_statistic < dfull_critical else 'Non-Stationary'
        else:
            for header in self.header_list:
                slope_minus_1 = self.dfull_slopes[header] - 1
                dfull_test_statistic = slope_minus_1 / self.dfull_standard_error_slopes[header]
                dfull_critical = mackinnoncrit(N=1, regression='c', nobs=self.n)[1]
                dfull_test_statistics_dict[header] = dfull_test_statistic
                dfull_critical_dict[header] = dfull_critical
                dfull_conclusion_dict[header] = 'Stationary' if dfull_test_statistic < dfull_critical else 'Non-Stationary'
        df_table = pd.DataFrame({
            'Slope': self.dfull_slopes,
            'Standard Error': self.dfull_standard_error_slopes,
            'Test Statistic': dfull_test_statistics_dict,
            'Critical Value': dfull_critical_dict,
            'Conclusion': dfull_conclusion_dict
        })
        return df_table

    def rmse(self, dict_of_lags):
    #dict_of_lags is in the format of {1:[1], 2:[1,4]} where the key represents the model iteration and the values is the list of the lags
        if self.AR is True:
            rmse_dict = {}
            for model_iteration, lags in dict_of_lags.items():
                model = Multilinear_Regression(dataframe=self.clean_df, AR=True, lag = lags)
                error = model.df['Residuals']
                squared_errors = error ** 2
                sum_of_squared_errors = squared_errors.sum()
                average_of_squared_errors = sum_of_squared_errors / len(error)
                rmse = np.sqrt(average_of_squared_errors)
                rmse_dict[model_iteration] = rmse
            rmse_table = pd.DataFrame({
                f'Model': [f'AR{lags}' for lags in dict_of_lags.values()],
                'RMSE': list(rmse_dict.values())
            })
            return rmse_table
        else:
            print("RMSE calculation is only implemented for AR models. Skipping.")

