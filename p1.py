from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

data = load_diabetes()
x = data.data[:, 2].reshape(-1, 1)
y = data.target

xtrain, xtest, ytrain, ytest = train_test_split(x, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(xtrain, ytrain)

pred = model.predict(xtest)

print("Перші 10 значень:")
print(f"{'Реальне':<12}{'Прогноз':<12}")

for a, b in zip(ytest[:10], pred[:10]):
    print(f"{a:<12.2f}{b:<12.2f}")
