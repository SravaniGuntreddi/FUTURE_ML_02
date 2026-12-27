from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


def evaluate_model(model, X_test, y_test):

    """
    Evaluate a trained classification model.
    """

    # Predict test data
    y_pred = model.predict(X_test)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)

    # Calculate precision, recall and F1-score
    report = classification_report(
        y_test,
        y_pred,
        zero_division=0
    )

    # Calculate confusion matrix
    matrix = confusion_matrix(
        y_test,
        y_pred
    )

    # Display results
    print("Accuracy:", accuracy)

    print("\nClassification Report:")
    print(report)

    print("\nConfusion Matrix:")
    print(matrix)

    return accuracy, report, matrix