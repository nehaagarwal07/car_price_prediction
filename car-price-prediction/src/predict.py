"""
predict.py
----------
Loads the trained model and predicts the selling price for a new car.
Great for a live demo during your presentation.

Run:
    python src/predict.py
"""

import joblib
import pandas as pd

model = joblib.load("models/car_price_model.pkl")

CURRENT_YEAR = 2026


def predict_price(car_name, year, present_price, kms_driven, fuel_type,
                   seller_type, transmission, owner):
    car_age = CURRENT_YEAR - year
    brand = car_name.split()[0].lower()

    input_df = pd.DataFrame([{
        "present_price": present_price,
        "kms_driven": kms_driven,
        "fuel_type": fuel_type,
        "seller_type": seller_type,
        "transmission": transmission,
        "owner": owner,
        "car_age": car_age,
        "brand": brand,
    }])

    predicted_price = model.predict(input_df)[0]
    return round(predicted_price, 2)


if __name__ == "__main__":
    # Example 1: a well-kept mid-range hatchback
    price1 = predict_price(
        car_name="swift", year=2019, present_price=6.5, kms_driven=30000,
        fuel_type="Petrol", seller_type="Dealer", transmission="Manual", owner=0
    )
    print(f"Example 1 (2019 Swift, showroom price 6.5L, 30k km): Rs. {price1} Lakhs")

    # Example 2: an older diesel SUV
    price2 = predict_price(
        car_name="fortuner", year=2015, present_price=30.0, kms_driven=80000,
        fuel_type="Diesel", seller_type="Individual", transmission="Automatic", owner=1
    )
    print(f"Example 2 (2015 Fortuner, showroom price 30L, 80k km): Rs. {price2} Lakhs")

    # Example 3: a cheap old hatchback with multiple owners
    price3 = predict_price(
        car_name="alto 800", year=2010, present_price=3.2, kms_driven=60000,
        fuel_type="Petrol", seller_type="Individual", transmission="Manual", owner=3
    )
    print(f"Example 3 (2010 Alto 800, showroom price 3.2L, 60k km): Rs. {price3} Lakhs")
