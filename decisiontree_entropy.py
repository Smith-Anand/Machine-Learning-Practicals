from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from dtreeviz import model

# Load dataset
iris = load_iris()
X = iris.data
y = iris.target

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Decision Tree (ID3-like using entropy)
clf = DecisionTreeClassifier(criterion="entropy", random_state=42)
clf.fit(X_train, y_train)

# Create visualization
viz = model(
    clf,
    X_train=X_train,
    y_train=y_train,
    feature_names=iris.feature_names,
    target_name="Species",
    class_names=list(iris.target_names)
)

# Display tree
viz.view()
