from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

data = load_diabetes()
x = data.data[:, 2].reshape(-1, 1)
y = data.target

xtrain, xtest, ytrain, ytest = train_test_split(x, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(xtrain, ytrain)

pred = model.predict(x)

points = sorted(zip(x.ravel(), pred))
lineX = [i[0] for i in points]
lineY = [i[1] for i in points]

plt.scatter(x, y, color="blue", label="Реальні дані")
plt.plot(lineX, lineY, color="red", label="Лінія регресії")

plt.xlabel("BMI")
plt.ylabel("Значення")
plt.legend()
plt.show()
