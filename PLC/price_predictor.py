import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error,r2_score

data=pd.read_excel("used_phone_prices_clean.xlsx")
"=================================Assigning Categories===================================="
num_col=["age_months","ram_gb","storage_gb","battery_mah","launch_price_rs"]
cat_col=["series","display_condition","camera_condition","brand"]
bin_col=["has_box","has_bill","has_charger","is_5g"]

"==============================Converting Into Binary Form============================"
def map_data(data):
    data["has_box"]=((data["has_box"].map({"yes":1,"no":0})).reset_index(drop=True))
    data["has_bill"]=((data["has_bill"].map({"yes":1,"no":0})).reset_index(drop=True))
    data["is_5g"]=((data["is_5g"].map({"yes":1,"no":0})).reset_index(drop=True))
    data["has_charger"]=((data["has_charger"].map({"yes":1,"no":0})).reset_index(drop=True))

"=============================Splitting Data========================================="
X=data.drop(columns=["price_rs"])
y=data["price_rs"]
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.25,random_state=45)

"=============================Organizing Data======================="
enc=OneHotEncoder(drop="first",sparse_output=False,handle_unknown="ignore")
x_cat_clean_train=enc.fit_transform(X_train[cat_col])
x_cat_clean_test=enc.transform(X_test[cat_col])

"============================Converting Data Into Numeric Form=========================="
scalar=StandardScaler()
x_scalar_train=scalar.fit_transform(X_train[num_col])
x_scalar_test=scalar.transform(X_test[num_col])

"=============================Finalizing Data========================="
def final(num_part,cat_part,data):
    final_data=pd.concat([
        pd.DataFrame(num_part,columns=num_col),
        pd.DataFrame(cat_part,columns=enc.get_feature_names_out()),
        data[bin_col].reset_index(drop=True)],axis=1
    )
    return final_data

X_train_final=final(x_scalar_train,x_cat_clean_train,X_train)
X_test_final=final(x_scalar_test,x_cat_clean_test,X_test)

"================================Training Model=========================="
model=LinearRegression()
model.fit(X_train_final, y_train)
result_train = model.predict(X_test_final)

phone={
    "brand":["Iphone"],
    "series":["Upper Flagship"],
    "age_months":["15"],
    "storage_gb":["256"],
    "ram_gb":["12"],
    "battery_mah":["4823"],
    "camera_condition":["Perfect"],
    "display_condition":["Perfect"],
    "has_box":["yes"],
    "has_bill":["yes"],
    "has_charger":["yes"],
    "is_5g":["yes"],
    "launch_price_rs":["140000"],
}

my_phone=pd.DataFrame(phone)
my_phone["brand"].str.strip().str.capitalize()
map_data(my_phone)

my_phone=final(scalar.transform(my_phone[num_col]),enc.transform(my_phone[cat_col]),my_phone)
result = model.predict(my_phone)[0]

if __name__=="__main__":
    
    print("---------Accuracy and Score-----------")
    print("Mean Absolute Error:",mean_absolute_error(y_test, result_train))
    print("r2_score:",r2_score(y_test,result_train))
    print(f"Your {phone["brand"][0]} can be best selled at ,₹{round(result,2)}")