from sklearn.linear_model import LogisticRegression

from src.utils import save_object

model = LogisticRegression()

save_object(
    "artifacts/model.pkl",
    model
)

print("Model Saved Successfully")