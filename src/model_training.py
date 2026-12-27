from sklearn.svm import LinearSVC


def train_category_model(X_train, y_category):

    """
    Train the support ticket category model.
    """

    category_model = LinearSVC()

    category_model.fit(X_train, y_category)

    return category_model


def train_priority_model(X_train, y_priority):

    """
    Train the support ticket priority model.
    """

    priority_model = LinearSVC(
        class_weight="balanced"
    )

    priority_model.fit(X_train, y_priority)

    return priority_model