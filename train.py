import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split , GridSearchCV
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose  import ColumnTransformer

# from sklearn import LinearRegression

# Load the dataset
df=pd.read_csv('C:/Users/anish/Downloads/AmesHousing.csv')


df['Total_Baths']=(df['Full Bath'].fillna(0)+(df['Half Bath'].fillna(0) * 0.5)+df['Bsmt Full Bath'].fillna(0))
# print(df[['Full Bath','Half Bath','Total_Baths']].head())


num_fea=[
    'Gr Liv Area',
    'Year Built',
    'Overall Qual',
    'Total_Baths',
    'Total Bsmt SF',
    'Garage Cars'
    ]

cat_fea=[
    'Neighborhood',
    'Exter Qual',
    'Kitchen Qual'
]

all_fea=num_fea+cat_fea

# Select features and target variable
X=df[all_fea]
y=df['SalePrice']


num_trans=SimpleImputer(strategy='median')


cat_trans=Pipeline(steps=[
    ('imputer',SimpleImputer(strategy='constant',fill_value='Missing')),
    ('one-hot',OneHotEncoder(handle_unknown='ignore'))
])


preprocessor=ColumnTransformer(
    transformers=[
        ('num',num_trans,num_fea),
        ('cat',cat_trans,cat_fea)
    ])


model=Pipeline(steps=[
    ('preprocessor',preprocessor),
    ('regressor',RandomForestRegressor(n_estimators=100,random_state=42))
])


param_grid = {
    'regressor__n_estimators': [100,150],
    'regressor__max_depth': [12,15],
    'regressor__min_samples_split': [2, 5]
}
# Split the dataset into training and testing sets
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)


grid_search = GridSearchCV(
    estimator=model,                           # The base factory assembly line
    param_grid=param_grid,                     # The 9 combinations to test
    cv=3,                                      # Test each combo 3 times to make sure it wasn't just "lucky"
    scoring='neg_mean_absolute_error',         # Tell it to focus on lowering the MAE!
    n_jobs=1,                                  #-1 Use 100% of your computer's CPU power
    verbose=2                                  # Print updates to the screen so we can watch it work
)

print("Starting Grid Search... 8 combinations x 3 folds = 24 fits...")
grid_search.fit(X_train,y_train)

print(f"The best settings found were:{grid_search.best_params_}")
best_model=grid_search.best_estimator_


predictions=best_model.predict(X_test)
mae=mean_absolute_error(y_test,predictions)
print(f"Mae: ${mae:,.2f}")
print(f"R2: {r2_score(y_test, predictions):.3f}")
print(f"Baseline MAE: ${mean_absolute_error(y_test, np.full(len(y_test), y_train.mean())):,.0f}")

# Saves the final model with compression (Level 3) to shrink size down to ~3MB
joblib.dump(best_model, 'house_price_model.pkl', compress=3)
print("Model saved successfully.")




# '''

'''
# Make predictions on the test set and evaluate the model
predictions=model.predict(X_test)
mae=mean_absolute_error(y_test,predictions)
print(f'Mean Absolute Error: {mae:,.2f}')

# Save the trained model to a file
joblib.dump(model,'house_price_model.pkl')
print("Model saved successfully.")
'''
# # --------------
# # Let's print the shape just to confirm we have the right data
# # print(f"Our X data now has {X.shape[1]} columns!")
# # --------------
# # --------------
# # model=LinearRegression()
# # model=RandomForestRegressor(n_estimators=100,random_state=42)
# # --------------

# '''