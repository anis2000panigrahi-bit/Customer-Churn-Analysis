from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

def train_model(X_train, X_test, y_train, y_test):

    model = RandomForestClassifier(random_state=42)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    report = classification_report(y_test, predictions)

    # Save model
    joblib.dump(model, "../outputs/churn_model.pkl")

    return accuracy, report