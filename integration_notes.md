# Integration Notes

## What the Model Predicts

The model predicts the continuous target variable **`price_jod`** (housing prices in Jordanian Dinars).
It relies on the following 5 input features:

- `area_sqm`: Total area in square meters.
- `bedrooms`: Number of bedrooms.
- `floor`: The apartment's floor level.
- `age_years`: Age of the property in years.
- `distance_to_center_km`: Distance to the city center in kilometers.

## Training Configuration

- **Number of Epochs:** 100
- **Learning Rate:** 0.01
- **Optimizer:** Adam
- **Loss Function:** Mean Squared Error (MSELoss)

## Training Outcome

- **Did the loss decrease?** Yes, the loss did decrease during the training process.
- **Final Loss Value:** `1943743488.00`

## Behavioral Observation

The loss values are extremely large (in the billions) and the learning progress was comparatively slow, decreasing only slightly from 1.95 billion to 1.94 billion across 100 epochs. This primarily occurs because the target variable (`price_jod`) was kept on its original massive scale (not standardized), resulting in huge squared errors that take a large amount of time to minimize with a learning rate of 0.01.
