import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib

def train_and_save_model():
    # 1. Load dataset
    try:
        titanic_data = pd.read_csv("titanic_train_data.csv")
    except FileNotFoundError:
        print("Error: Please ensure 'titanic_train_data.csv' is in the same directory.")
        return

    # 2. Handle missing values (Fixed Pandas axis and inplace warnings)
    titanic_data = titanic_data.drop(columns=['Cabin'])
    titanic_data["Age"] = titanic_data["Age"].fillna(titanic_data["Age"].median())
    titanic_data["Embarked"] = titanic_data["Embarked"].fillna(titanic_data["Embarked"].mode()[0])

    # 3. Encode categorical columns
    titanic_data = titanic_data.replace({
        'Sex': {'male': 0, 'female': 1},
        'Embarked': {'S': 0, 'C': 1, 'Q': 2}
    })

    # 4. Separate features and target (Fixed target leakage/100% accuracy bug)
    X = titanic_data.drop(columns=['Name', 'PassengerId', 'Ticket', 'Survived'])
    Y = titanic_data['Survived']

    # 5. Split the data into training and testing sets
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=2)

    # 6. Train the Logistic Regression model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, Y_train)
    
    # 7. Calculate and print realistic accuracy
    train_acc = accuracy_score(model.predict(X_train), Y_train)
    test_acc = accuracy_score(model.predict(X_test), Y_test)
    print(f"Training Accuracy: {train_acc:.2f}")
    print(f"Testing Accuracy: {test_acc:.2f}")

    # 8. Save the trained model to a file
    joblib.dump(model, 'titanic_model.pkl')
    print("Model successfully saved as 'titanic_model.pkl'!")

if __name__ == "__main__":
    train_and_save_model()