from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.base import BaseEstimator, clone
# BaseEstimator ใช้กำหนดโครงสร้างและพฤติกรรมมาตรฐานร่วมกันให้กับ Machine Learning Models และ Transformers
def build_pipeline(preprocessor:ColumnTransformer,model:BaseEstimator)-> Pipeline : # จะได้ Base ในการส่ง Model มารับได้หลายโมเดล
    return Pipeline(
        steps=[
            ("preprocessor",clone(preprocessor)),
            ("model",clone(model))
        ]
    )