# Student Dropout Prediction
This project aims to predict student dropout and academic success using demographic, socioeconomic, and academic data. The project is implemented in Python.

## Data
The data is sourced from Kaggle and contains information on 4424 students across several attributes like gender, age, nationality, qualifications, academic performance etc. More details on the data dictionary can be found in the link below.
- Dataset Link: _https://www.kaggle.com/datasets/thedevastator/higher-education-predictors-of-student-retention_

## Notebooks
The Python implementations are in the following notebooks in the _src_ folder:

- _student_predictions.ipynb_: Interactive Python notebook implementing including data preprocessing, EDA, machine learning models, and deep learning models.
- _student_predictions.py_: Complete Python implementation including data preprocessing, EDA, machine learning models, and deep learning models.
- _student_predictions.R_: Complete R implementation including data preprocessing, EDA, machine learning models, and deep learning models.

## Frontend (React)
The frontend of the application is built using **React**, providing a dynamic and responsive user interface. It allows users to easily input student data (such as demographic, socioeconomic, and academic attributes) through an intuitive form. The frontend interacts with the backend via RESTful APIs to submit data and display dropout predictions in real-time.

## Backend (FastAPI)
The backend is powered by **FastAPI**, a high-performance Python web framework. It acts as the bridge between the React frontend and the predictive models. The core responsibilities of the backend include:
- Exposing API endpoints to securely receive data from the frontend.
- Handling incoming data validation and necessary preprocessing.
- Loading the pre-trained machine learning models and executing inference on the student data.
- Returning the dropout prediction results back to the frontend.

## Machine Learning Models
The following machine learning and deep learning models are implemented:

### Machine Learning

- Logistic Regression
- K-Nearest Neighbors
- Random Forest (primary model)
- Decision Tree
- Support Vector Machine

### Deep Learning

- 2-layer Neural Network
- 3-layer Neural Network
- 5-layer Neural Network with Dropout
- Convolutional Neural Network (best performer)

## Usage
The notebooks can be run end-to-end to reproduce the analysis and modeling pipeline. Models are evaluated using 5-fold stratified cross validation. Class imbalance is handled via oversampling and undersampling techniques.

### The Python notebook requires the following key libraries:

- Pandas, NumPy, Matplotlib, Seaborn
- Scikit-learn, Keras, Tensorflow


Let me know if you have any questions.
