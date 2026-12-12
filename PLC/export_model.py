import joblib
import price_predictor as base

joblib.dump({
    "model":base.model,
    "enc":base.enc,
    "scalar":base.scalar,
    "num_col":base.num_col,
    "cat_col":base.cat_col,
    "bin_col":base.bin_col
},"exported_model.joblib")

print("Logic Saved")