import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats
from sklearn.preprocessing import RobustScaler
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV
from sklearn.utils import resample
rs = RobustScaler()
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score,roc_auc_score,roc_curve
import warnings
warnings.filterwarnings('ignore')
df = pd.read_csv("engine_data.csv")
print(df.head())
df.shape
df.columns
df.info()
r=4
c=2
it=1
for i in ['Engine rpm', 'Lub oil pressure', 'Fuel pressure', 'Coolant pressure','lub oil temp', 'Coolant temp']:
    plt.subplot(r,c,it)
    sns.kdeplot(df[i])
    plt.grid()
    it+=1
plt.tight_layout()
plt.show()

sns.countplot(x=df['Engine Condition'])
plt.show()

r=4
c=2
it=1
for i in ['Engine rpm', 'Lub oil pressure', 'Fuel pressure', 'Coolant pressure',
       'lub oil temp', 'Coolant temp']:
    plt.subplot(r,c,it)
    sns.barplot(x='Engine Condition',y=i,data=df)
    plt.grid()
    it+=1
plt.tight_layout()
plt.show()
df.head()

pvalue=[]
for i in ['Engine rpm', 'Lub oil pressure', 'Fuel pressure', 'Coolant pressure','lub oil temp', 'Coolant temp']:
    a=df[df['Engine Condition']==0][i]
    b=df[df['Engine Condition']==1][i]
    stat,pval = stats.ttest_ind(a,b)
    pvalue.append(pval)
sig = pd.DataFrame({'Features':['Engine rpm', 'Lub oil pressure', 'Fuel pressure', 'Coolant pressure','lub oil temp', 'Coolant temp'],'p-val':pvalue})
print(sig)
df.head()

y = df['Engine Condition']
x = df.drop('Engine Condition',axis=1)

xtrain,xtest,ytrain,ytest = train_test_split(
    x,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# Rebalance only the training set via random oversampling of the minority class.
train_df = xtrain.copy()
train_df['Engine Condition'] = ytrain.values

majority_df = train_df[train_df['Engine Condition'] == 1]
minority_df = train_df[train_df['Engine Condition'] == 0]

minority_upsampled = resample(
    minority_df,
    replace=True,
    n_samples=len(majority_df),
    random_state=42
)

train_balanced = pd.concat([majority_df, minority_upsampled], axis=0).sample(frac=1, random_state=42)
xtrain = train_balanced.drop('Engine Condition', axis=1)
ytrain = train_balanced['Engine Condition']

print("Class distribution before balancing:")
print(y.value_counts())
print("Class distribution in balanced training set:")
print(ytrain.value_counts())

xtrain = pd.DataFrame(rs.fit_transform(xtrain),columns=xtrain.columns)
xtest = pd.DataFrame(rs.transform(xtest),columns=xtest.columns)  # Fixed: use transform, not fit_transform

rf=RandomForestClassifier(class_weight='balanced', random_state=42)
knn=KNeighborsClassifier()

# Add class_weight='balanced' to handle class imbalance and improve precision
svm = SVC(kernel='rbf', C=10.0, gamma='scale', class_weight='balanced')
def predictor(model_name, model_type='SVM'):
    print("For the {}".format(model_type))
    model_name.fit(xtrain, ytrain)
    
    # Predictions
    y_pred_train = model_name.predict(xtrain)
    y_pred_test = model_name.predict(xtest)
    
    # Model evaluation
    print("The TRAIN accuracy is", accuracy_score(ytrain, y_pred_train)*100)
    fpr, tpr, thresholds = roc_curve(ytrain, model_name.decision_function(xtrain))
    plt.plot(fpr, tpr, label='Train ROC Curve')
    
    print("--" * 50)
    
    print("The TEST accuracy is", accuracy_score(ytest, y_pred_test)*100)
    fpr, tpr, thresholds = roc_curve(ytest, model_name.decision_function(xtest))
    plt.plot(fpr, tpr, label='Test ROC Curve')
    
    # Additional evaluation metrics and visualizations can be added here
    
    plt.plot([0, 1], [0, 1], linestyle='--', color='grey')
    plt.legend()
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('{} Model Evaluation'.format(model_type))
    plt.show()
    from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
    cm = confusion_matrix(ytest, y_pred_test)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=[False, True])
    disp.plot()
    plt.show()

# Support Vector Machine (SVM)
predictor(svm, model_type='SVM')



knn = KNeighborsClassifier()
# Improved: Test multiple k values (rule of thumb: sqrt(n_samples) ≈ 121)
# Added weights parameter to give more importance to closer neighbors
params = [{'n_neighbors':[5, 11, 21, 51, 101],'weights': ['uniform', 'distance'],'metric':['euclidean','manhattan']}]
grd = GridSearchCV(estimator=knn,param_grid=params, cv=5, scoring='f1')  # Use F1 for imbalanced data
grd_model = grd.fit(xtrain,ytrain)
grd_best=grd_model.best_params_
print(grd_model.best_params_)
knn = KNeighborsClassifier(**grd_best)
knn_model = knn.fit(xtrain,ytrain)
knn_model
y_pred_train = knn_model.predict(xtrain)
y_pred_test = knn_model.predict(xtest)
Train_accuracy=accuracy_score(ytrain,y_pred_train)*100
Test_accuracy=accuracy_score(ytest,y_pred_test)*100
print("For the KNN")
print("TRAIN accuracy is ",Train_accuracy)
print("--" * 50)
print("TEST accuracy is ",Test_accuracy)
plt.barh(xtrain.columns,rf.fit(xtrain,ytrain).feature_importances_)
plt.show()

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
cm = confusion_matrix(ytest, y_pred_test)
disp = ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=[False, True])
disp.plot()
plt.show()

from sklearn.metrics import precision_score, recall_score, f1_score

# KNN Model Evaluation
print("For KNN:")
y_pred_knn_test = knn_model.predict(xtest)
precision_knn = precision_score(ytest, y_pred_knn_test)
recall_knn = recall_score(ytest, y_pred_knn_test)
f1_knn = f1_score(ytest, y_pred_knn_test)

print("Precision:", precision_knn)
print("Recall:", recall_knn)
print("F1 Score:", f1_knn)

# SVM Model Evaluation
print("\nFor SVM:")
y_pred_svm_test = svm.predict(xtest)
precision_svm = precision_score(ytest, y_pred_svm_test)
recall_svm = recall_score(ytest, y_pred_svm_test)
f1_svm = f1_score(ytest, y_pred_svm_test)

print("Precision:", precision_svm)
print("Recall:", recall_svm)
print("F1 Score:", f1_svm)