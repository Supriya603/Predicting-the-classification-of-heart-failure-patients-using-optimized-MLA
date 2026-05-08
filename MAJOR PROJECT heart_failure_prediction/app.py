from flask import Flask,render_template,request,redirect,url_for,session
import pandas as pd
import joblib
import os
from db_config import get_connection
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import joblib


app = Flask(__name__)
app.secret_key="heart_secret"

DATASET_PATH="static/dataset/heart.csv"

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/admin_login",methods=["POST"])
def admin_login():

    username=request.form["username"]
    password=request.form["password"]

    conn=get_connection()
    cursor=conn.cursor()

    query="SELECT * FROM admin WHERE username=%s AND password=%s"
    cursor.execute(query,(username,password))

    admin=cursor.fetchone()

    if admin:
        session["admin"]=username
        return redirect("/admin_home")
    else:
        return "Invalid Login"


@app.route("/admin_home")
def admin_home():
    return render_template("admin_home.html")

@app.route("/upload_dataset", methods=["GET","POST"])
def upload_dataset():

    message = ""

    if request.method == "POST":

        file = request.files["dataset"]

        if file.filename != "":

            path = "static/dataset/" + file.filename

            file.save(path)

            message = "Dataset Uploaded Successfully"

        else:

            message = "Please select a file"

    return render_template("upload_dataset.html", message=message)

@app.route("/view_dataset")
def view_dataset():

    df=pd.read_csv(DATASET_PATH)

    data=df.values.tolist()

    return render_template("view_dataset.html",data=data)


@app.route("/predict",methods=["GET","POST"])
def predict():

    if request.method=="POST":

        features=[
        request.form["age"],
        request.form["anaemia"],
        request.form["cpk"],
        request.form["diabetes"],
        request.form["ejection_fraction"],
        request.form["bp"],
        request.form["platelets"],
        request.form["serum_creatinine"],
        request.form["serum_sodium"],
        request.form["sex"],
        request.form["smoking"],
        request.form["time"]
        ]

        model=joblib.load("model.pkl")

        prediction=model.predict([features])

        result="Heart Failure" if prediction[0]==1 else "No Heart Failure"

        conn=get_connection()
        cursor=conn.cursor()

        query="""INSERT INTO predictions(
        age,anaemia,creatinine_phosphokinase,diabetes,
        ejection_fraction,high_blood_pressure,platelets,
        serum_creatinine,serum_sodium,sex,smoking,time,prediction)
        VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        """

        cursor.execute(query,(*features,result))
        conn.commit()

        return render_template("predict.html",result=result)

    return render_template("predict.html")


@app.route("/view_predictions")
def view_predictions():

    conn=get_connection()
    cursor=conn.cursor()

    cursor.execute("SELECT * FROM predictions")

    data=cursor.fetchall()

    return render_template("view_predictions.html",data=data)
@app.route("/run_algorithm/<name>")
def run_algorithm(name):

    df = pd.read_csv("static/dataset/heart.csv")

    X = df.drop("DEATH_EVENT",axis=1)
    y = df["DEATH_EVENT"]

    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2)

    if name == "logistic":
        model = LogisticRegression(max_iter=1000)
        algo = "Logistic Regression"

    elif name == "dt":
        model = DecisionTreeClassifier()
        algo = "Decision Tree"

    elif name == "rf":
        model = RandomForestClassifier(n_estimators=200)
        algo = "Random Forest"

    elif name == "knn":
        model = KNeighborsClassifier()
        algo = "KNN"

    elif name == "svm":
        from sklearn.svm import LinearSVC

        model = LinearSVC(max_iter=5000)
        algo = "SVM"


    model.fit(X_train,y_train)

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test,y_pred)
    pre = precision_score(y_test,y_pred)
    rec = recall_score(y_test,y_pred)
    f1 = f1_score(y_test,y_pred)

    cm = confusion_matrix(y_test,y_pred)

    plt.figure(figsize=(5,4))
    sns.heatmap(cm,annot=True,cmap="Blues")
    plt.title(algo + " Confusion Matrix")

    path = "static/results/"+name+"_cm.png"

    plt.savefig(path)

    joblib.dump(model,"model.pkl")

    return render_template(
        "algorithm_result.html",
        algo=algo,
        accuracy=round(acc,3),
        precision=round(pre,3),
        recall=round(rec,3),
        f1=round(f1,3),
        image=path
    )
@app.route("/run_algorithm/<name>")
def execute_algorithm(name):

    df = pd.read_csv("static/dataset/heart.csv")

    X = df.drop("DEATH_EVENT", axis=1)
    y = df["DEATH_EVENT"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    if name == "logistic":
        model = LogisticRegression(max_iter=1000)
        algo = "Logistic Regression"

    elif name == "dt":
        model = DecisionTreeClassifier()
        algo = "Decision Tree"

    elif name == "rf":
        model = RandomForestClassifier()
        algo = "Random Forest"

    model.fit(X_train, y_train)

    pred = model.predict(X_test)

    acc = accuracy_score(y_test, pred)

    return render_template("algorithm_result.html",
                           algo=algo,
                           accuracy=round(acc,3))


@app.route("/register",methods=["GET","POST"])
def register():

    if request.method=="POST":

        name=request.form["name"]
        email=request.form["email"]
        password=request.form["password"]
        phone=request.form["phone"]

        conn=get_connection()
        cursor=conn.cursor()

        query="INSERT INTO users(name,email,password,phone) VALUES(%s,%s,%s,%s)"
        cursor.execute(query,(name,email,password,phone))

        conn.commit()

        return redirect("/")

    return render_template("register.html")

@app.route("/user_login",methods=["POST"])
def user_login():

    email=request.form["email"]
    password=request.form["password"]

    conn=get_connection()
    cursor=conn.cursor()

    query="SELECT * FROM users WHERE email=%s AND password=%s"

    cursor.execute(query,(email,password))

    user=cursor.fetchone()

    if user:

        session["user"]=email

        return redirect("/predict")

    else:

        return "Invalid Login"

@app.route("/dataset_preprocessing")
def dataset_preprocessing():

    import pandas as pd

    df = pd.read_csv("static/dataset/heart.csv")

    shape = df.shape
    null_values = df.isnull().sum()

    columns = list(df.columns)

    return render_template(
        "dataset_preprocessing.html",
        shape=shape,
        null_values=null_values,
        columns=columns
    )
@app.route("/feature_selection")
def feature_selection():

    import pandas as pd
    import matplotlib.pyplot as plt

    df = pd.read_csv("static/dataset/heart.csv")

    corr = df.corr()

    plt.figure(figsize=(10,8))

    import seaborn as sns
    sns.heatmap(corr, annot=False)

    plt.title("Feature Correlation")

    plt.savefig("static/results/feature_correlation.png")

    return render_template("feature_selection.html")

@app.route("/run_algorithms")
def run_algorithms():

    return render_template("run_algorithms.html")
@app.route("/compare_algorithms")
def compare_algorithms():

    import pandas as pd
    import matplotlib.pyplot as plt
    import joblib

    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score

    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import LinearSVC


    df = pd.read_csv("static/dataset/heart.csv")

    # 🔹 Sample dataset to speed up training
    df = df.sample(n=50000, random_state=42)

    X = df.drop("DEATH_EVENT",axis=1)
    y = df["DEATH_EVENT"]

    X_train,X_test,y_train,y_test = train_test_split(
        X,y,test_size=0.2,random_state=42
    )

    algorithms = {

        "Logistic Regression": LogisticRegression(max_iter=5000),

        "Decision Tree": DecisionTreeClassifier(),

        "Random Forest": RandomForestClassifier(n_estimators=50),

        "KNN": KNeighborsClassifier(n_neighbors=5),

        "SVM": LinearSVC(max_iter=5000)

    }

    results = []

    names = []
    accuracies = []

    best_acc = 0
    best_model = None

    for name,model in algorithms.items():

        model.fit(X_train,y_train)

        pred = model.predict(X_test)

        acc = accuracy_score(y_test,pred)
        pre = precision_score(y_test,pred)
        rec = recall_score(y_test,pred)
        f1 = f1_score(y_test,pred)

        results.append({
            "name":name,
            "accuracy":round(acc,3),
            "precision":round(pre,3),
            "recall":round(rec,3),
            "f1":round(f1,3)
        })

        names.append(name)
        accuracies.append(acc)

        if acc > best_acc:
            best_acc = acc
            best_model = model

    joblib.dump(best_model,"model.pkl")

    plt.figure(figsize=(8,5))
    plt.bar(names,accuracies)
    plt.xticks(rotation=25)
    plt.title("Algorithm Accuracy Comparison")
    plt.ylabel("Accuracy")

    plt.savefig("static/results/accuracy_graph.png")

    return render_template(
        "compare_algorithms.html",
        results=results
    )
@app.route("/confusion_matrix")
def confusion_matrix_page():

    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns

    from sklearn.model_selection import train_test_split
    from sklearn.metrics import confusion_matrix
    from sklearn.ensemble import RandomForestClassifier


    df = pd.read_csv("static/dataset/heart.csv")

    # sampling for faster execution
    df = df.sample(n=50000, random_state=42)

    X = df.drop("DEATH_EVENT",axis=1)
    y = df["DEATH_EVENT"]

    X_train,X_test,y_train,y_test = train_test_split(
        X,y,test_size=0.2,random_state=42
    )

    model = RandomForestClassifier(n_estimators=50)

    model.fit(X_train,y_train)

    pred = model.predict(X_test)

    cm = confusion_matrix(y_test,pred)

    plt.figure(figsize=(6,5))

    sns.heatmap(cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=["No Failure","Failure"],
                yticklabels=["No Failure","Failure"])

    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix - Random Forest")

    path = "static/results/confusion_matrix.png"

    plt.savefig(path)

    return render_template(
        "confusion_matrix.html",
        image=path
    )
@app.route("/accuracy_graph")
def accuracy_graph():

    import pandas as pd
    import matplotlib.pyplot as plt

    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score

    from sklearn.linear_model import LogisticRegression
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import LinearSVC


    df = pd.read_csv("static/dataset/heart.csv")

    # sample dataset for faster execution
    df = df.sample(n=50000, random_state=42)

    X = df.drop("DEATH_EVENT", axis=1)
    y = df["DEATH_EVENT"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    algorithms = {

        "Logistic": LogisticRegression(max_iter=5000),

        "Decision Tree": DecisionTreeClassifier(),

        "Random Forest": RandomForestClassifier(n_estimators=50),

        "KNN": KNeighborsClassifier(),

        "SVM": LinearSVC(max_iter=5000)

    }

    names = []
    accuracies = []

    for name, model in algorithms.items():

        model.fit(X_train, y_train)

        pred = model.predict(X_test)

        acc = accuracy_score(y_test, pred)

        names.append(name)
        accuracies.append(acc)

    plt.figure(figsize=(8,5))

    plt.bar(names, accuracies, color="skyblue")

    plt.title("Algorithm Accuracy Comparison")

    plt.ylabel("Accuracy")

    plt.xlabel("Algorithms")

    plt.xticks(rotation=25)

    path = "static/results/accuracy_graph.png"

    plt.savefig(path)

    return render_template(
        "accuracy_graph.html",
        image=path
    )

@app.route("/view_users")
def view_users():

    conn = get_connection()

    cursor = conn.cursor()

    query = "SELECT * FROM users"

    cursor.execute(query)

    users = cursor.fetchall()

    conn.close()

    return render_template(
        "view_users.html",
        users=users
    )

@app.route("/logout")
def logout():
    session.clear()
    return redirect("/")

if __name__=="__main__":
    app.run(debug=True)