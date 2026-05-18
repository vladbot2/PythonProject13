from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

data = load_diabetes()
x = data.data[:, 2].reshape(-1, 1)
y = data.target

xtrain, xtest, ytrain, ytest = train_test_split(x, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(xtrain, ytrain)

pred = model.predict(xtest)

mae = mean_absolute_error(ytest, pred)
mse = mean_squared_error(ytest, pred)
r2 = r2_score(ytest, pred)

print(f"{'Метрика':<10}{'Значення':<12}")
print(f"{'MAE':<10}{mae:<12.4f}")
print(f"{'MSE':<10}{mse:<12.4f}")
print(f"{'R2':<10}{r2:<12.4f}")
