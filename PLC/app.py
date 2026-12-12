from flask import Flask,request,render_template
import joblib
import pandas as pd

saved=joblib.load("exported_model.joblib")
model,enc,scalar=saved["model"],saved["enc"],saved["scalar"]
num_col,cat_col,bin_col=saved["num_col"],saved["cat_col"],saved["bin_col"]


app=Flask(__name__)

@app.route("/",methods=["GET","POST"])
def load():
    price=None 

    if request.method=="POST":
        data=pd.DataFrame({
            "brand":[request.form.get("brand")],
            "series":[request.form.get("series")],
            "age_months":[request.form.get("age_months")],
            "launch_price_rs":[request.form.get("launch_price_rs")],
            "storage_gb":[request.form.get("storage_gb")],
            "ram_gb":[request.form.get("ram_gb")],
            "battery_mah":[request.form.get("battery_mah")],
            "camera_condition":[request.form.get("camera_condition")],
            "display_condition":[request.form.get("display_condition")],
            "has_box":[int("has_box" in request.form)],
            "has_bill":[int("has_bill" in request.form)],
            "is_5g":[int("is_5g" in request.form)],
            "has_charger":[int("has_charger" in request.form)],
        })

    
        data_final=pd.concat([
            pd.DataFrame(scalar.transform(data[num_col]),columns=num_col),
            pd.DataFrame(enc.transform(data[cat_col]),columns=enc.get_feature_names_out()),
            data[bin_col].reset_index(drop=True)
                ],axis=1)
        
        price=round(model.predict(data_final)[0])
        print(data["brand"].iloc(0))
        return render_template("result.html",price=price,brand=data["brand"].iloc[0])
    
    return render_template("index.html")

if __name__=="__main__":
    app.run(debug=True)