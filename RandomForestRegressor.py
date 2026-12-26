import os
import math
import numpy as np
import pandas as pd 
import matplotlib as plot 
from sklearn.model_selection import train_test_split,cross_val_score,KFold,GridSearchCV
from sklearn.metrics import mean_squared_error, root_mean_squared_error,r2_score
from sklearn.ensemble import RandomForestRegressor 
from Data_Processing import RandomForestRegressor_Data_Preparation

Initial_Data=pd.read_csv('Dataset/Processed/DataForRandomForest.csv')

X_predictors=Initial_Data.drop(['lap'],axis=1)

Y_target=Initial_Data['lap']

X_train, X_test, Y_train, Y_test=train_test_split(X_predictors,Y_target,test_size=0.2,random_state=1)
num_trees=np.arange(100,1001,100) 

X_train.shape[1]

num_features=np.arange(2,6)

num_hyperparameter_combinations=len(num_trees)*len(num_features)

Hyprerparameter_GridSearch={'n_estimators': num_trees,'max_features':num_features}

Cross_Validation_Set_Up=KFold(n_splits=5, shuffle=True, random_state=1)

Grid_Search_Set=GridSearchCV(estimator=RandomForestRegressor(random_state=1),param_grid=Hyprerparameter_GridSearch,cv=Cross_Validation_Set_Up,scoring='neg_mean_squared_error',n_jobs=-1,verbose=2)
Grid_Search_Set.fit(X_train,Y_train)
lowest_mean_cv_mse=np.round(-Grid_Search_Set.best_score_,2)

cv_results_rfs_df=pd.DataFrame(Grid_Search_Set.cv_results_)
cv_results_rfs_df.info()
cv_results_rfs_df[['mean_test_score','param_n_estimators', 'param_max_features','mean_test_score','std_test_score','rank_test_score']]
new_cv_results_rfs_df=cv_results_rfs_df[['mean_test_score','param_n_estimators', 'param_max_features','std_test_score','rank_test_score']].copy()
new_cv_results_rfs_df['mean_cv_mse']= -np.round(new_cv_results_rfs_df['mean_test_score'],2)
new_cv_results_rfs_df.drop(['mean_test_score'],axis=1,inplace=True)


Best_Random_Forest= RandomForestRegressor(n_estimators=1000, max_features=5, random_state=1,n_jobs=-1,verbose=2)
Best_Random_Forest.fit(X_train,Y_train)

df_feature_importance=pd.Series(data=Best_Random_Forest.feature_importances_,index=X_train.columns, name='Predictor Importance in Forest')
df_feature_importance.sort_values(ascending=False)

Y_prediction=Best_Random_Forest.predict(X_test)

rmse_evaluation=root_mean_squared_error(Y_test,Y_prediction)
rmse_evaluation=np.round(rmse_evaluation,2)

mean_lap=np.mean(Y_target)
coefficient_var=np.round(rmse_evaluation/mean_lap,4)
print('RMSE:',rmse_evaluation)
print('RMSE %',coefficient_var*100)







