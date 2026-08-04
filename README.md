**Project Title: Forest Fire Area Prediction using Neural Networks**

**Overview**
This project focuses on predicting the burned area of forest fires using a Neural Network (NN) model. Leveraging historical forest fire data, the model aims to learn complex relationships between various environmental factors and the resulting fire damage. The goal is to develop a predictive tool that can assist in fire prevention strategies and resource allocation.

**Dataset:**
The dataset used (forestfires.csv) contains various meteorological and geographical features, along with the area column representing the burned area of the forest. Key features include:

•	**Geographical:** X (spatial coordinate), Y (spatial coordinate)

•	**Meteorological:** temp (temperature), RH (relative humidity), wind (wind speed), rain (rain)

•	**Fire Weather Indices:** FFMC (Fine Fuel Moisture Code), DMC (Duff Moisture Code), DC (Drought Code), ISI (Initial Spread Index)

•	**Categorical:** month (month of the year), day (day of the week), size_category (binary classification of fire size: small/large)


**Methodology**

**Data Preprocessing:** The forestfires.csv dataset was loaded, and initial data exploration (nulls, duplicates, data types) was performed. Categorical features like month and day were One-Hot Encoded, and the size_category was numerically mapped.

**Feature Scaling:** All numerical features were scaled using StandardScaler to prepare them for the neural network.

**Model Development:** A Keras Sequential Neural Network model was built with multiple Dense layers (128, 64, 32 neurons) and a single output neuron for regression. The model was compiled with the Adam optimizer and mean_squared_error (MSE) loss.

**Training:** The model was trained for 50 epochs on a GPU using a batch size of 64.


**Technologies Used**

•	Python

•	pandas: Data manipulation and analysis

•	numpy: Numerical operations

•	scikit-learn: Data preprocessing (StandardScaler, train_test_split), R2 score calculation

•	TensorFlow/Keras: Building, training, and evaluating the Neural Network model


**Results**
The model achieved a Mean Absolute Error (MAE) of approximately 20.01 and an R2 Score of 0.148. The training on a GPU took approximately 11.97 seconds. While the MAE provides a measure of average error magnitude, the R2 score suggests that the current model captures a relatively small portion of the variance in the burned area, indicating room for further improvement.
