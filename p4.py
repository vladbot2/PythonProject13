from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error


def gradient(xtrain, ytrain):
    w = 0
    b = 0
    n = len(ytrain)
    step = 0.1

    for i in range(10000):
        pred = w * xtrain.ravel() + b

        dw = (2 / n) * sum((pred - ytrain) * xtrain.ravel())
        db = (2 / n) * sum(pred - ytrain)

        w = w - step * dw
        b = b - step * db

    return w, b


data = load_diabetes()
x = data.data[:, 2].reshape(-1, 1)
y = data.target

xtrain, xtest, ytrain, ytest = train_test_split(x, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(xtrain, ytrain)

pred1 = model.predict(xtest)

w, b = gradient(xtrain, ytrain)
pred2 = w * xtest.ravel() + b

mae1 = mean_absolute_error(ytest, pred1)
mae2 = mean_absolute_error(ytest, pred2)

print("Моя модель:")
print(f"w = {w:.4f}")
print(f"b = {b:.4f}")

print()
print(f"{'Модель':<22}{'MAE':<12}")
print(f"{'LinearRegression':<22}{mae1:<12.4f}")
print(f"{'Gradient':<22}{mae2:<12.4f}")
